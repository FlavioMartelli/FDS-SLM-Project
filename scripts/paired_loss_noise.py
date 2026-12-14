"""Per-sequence held-out CE for several checkpoints on the same fixed sequences (Track F noise floor).

The course/Track F loss evaluations report one mean CE over a fixed set of 2048-token sequences.
This script scores every sequence separately, with exactly the same sequences, targets and model
loss as train.evaluate() (contiguous rows from position 0, full vocabulary), and reports:

  * per checkpoint: mean CE and its standard error across sequences;
  * per pair of checkpoints: the mean difference and its *paired* standard error
    sd(d_i) / sqrt(n), where d_i is the per-sequence difference. Because every model sees the
    same sequences, the paired error is the relevant uncertainty for "is B lower than A".

The standard error describes sampling of sequences from this held-out stream (documents are
packed, so neighbouring sequences can share a document; treat it as approximate). It does not
cover seed or data-order variation between training runs.

    python scripts/paired_loss_noise.py --checkpoint base=baselines/50b/final_l3_mix.pt \
        --checkpoint A=runs/it_cpt_1b_A_it/final_italian.pt --out reports/track_f/paired_loss_dev.json
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from italian_data import FILES, load_italian_metadata  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from train import MemmapTokenLoader, autocast_context, choose_device, choose_dtype, sha256_file  # noqa: E402
from validation_reference import VALIDATION_TOKENS, verify_validation_reference  # noqa: E402

SEQ_LEN = 2048


def per_sequence_losses(model, path: Path, sequences: int, device, dtype, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Mean CE of each of the first `sequences` rows, exactly as train.evaluate() lays them out."""
    loader = MemmapTokenLoader(path, 1, seq_len, device, seed=1387)
    if sequences * seq_len + 1 > len(loader.tokens):
        raise ValueError(f"{path} is too short for {sequences} sequences without repeating data")
    loader.reset(0)
    out = np.empty(sequences, dtype=np.float64)
    with torch.no_grad():
        for i in range(sequences):
            x, y = loader.next_batch(batch_size=1)
            with autocast_context(device, dtype):
                out[i] = float(model(x, y))
    if not np.isfinite(out).all():
        raise ValueError("Non-finite per-sequence loss")
    return out


def load_model(path: Path, device):
    # Only load instructor-provided or self-produced checkpoints: they use pickle.
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = "flash" if device.type == "cuda" else "sdpa"
    cfg.loss_backend = "liger" if device.type == "cuda" else "chunked"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    del state
    return model.to(device).eval(), cfg


def summarize(losses: dict[str, np.ndarray]) -> dict:
    n = len(next(iter(losses.values())))
    models = {name: {"mean": float(v.mean()), "se": float(v.std(ddof=1) / math.sqrt(n))}
              for name, v in losses.items()}
    pairs = {}
    for a, b in combinations(losses, 2):
        d = losses[b] - losses[a]
        se = float(d.std(ddof=1) / math.sqrt(n))
        pairs[f"{b} - {a}"] = {"mean_difference": float(d.mean()), "paired_se": se,
                               "ci95": [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)],
                               "fraction_of_sequences_lower_for_" + b: float((d < 0).mean())}
    return {"sequences": n, "models": models, "pairs": pairs}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--italian-data-dir", type=Path, default=ROOT / "data/italian_v1")
    p.add_argument("--italian-split", choices=["dev", "test"], default="dev")
    p.add_argument("--italian-sequences", type=int, default=512)
    p.add_argument("--english-dir", type=Path, default=ROOT / "baselines/validation")
    p.add_argument("--english-sequences", type=int, default=128)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    args = p.parse_args()

    checkpoints = {}
    for spec in args.checkpoint:
        name, _, path = spec.partition("=")
        if not path:
            p.error(f"--checkpoint expects NAME=PATH, got {spec!r}")
        checkpoints[name] = Path(path)
    load_italian_metadata(args.italian_data_dir, verify_hashes=(args.italian_split,))
    italian = args.italian_data_dir / FILES[args.italian_split]
    english = args.english_dir / "val_l2.bin"
    verify_validation_reference(english, VALIDATION_TOKENS)
    streams = {f"italian_{args.italian_split}": (italian, args.italian_sequences),
               "english_l2": (english, args.english_sequences)}

    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    torch.set_float32_matmul_precision("high")
    losses = {s: {} for s in streams}
    hashes = {}
    for name, path in checkpoints.items():
        hashes[name] = sha256_file(path)
        model, cfg = load_model(path, device)
        for stream, (file, n) in streams.items():
            losses[stream][name] = per_sequence_losses(model, file, n, device, dtype)
            print(f"{name:>6s} {stream:>12s}: mean CE {losses[stream][name].mean():.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "checkpoints": {n: {"path": str(p), "sha256": hashes[n]} for n, p in checkpoints.items()},
        "streams": {s: {"file": str(f), "sha256": sha256_file(f), "sequences": n, "sequence_length": SEQ_LEN}
                    for s, (f, n) in streams.items()},
        "batch_size": 1, "device": str(device), "dtype": str(dtype),
        "attention_backend": cfg.attn_backend, "loss_backend": cfg.loss_backend,
        "torch_version": torch.__version__,
        "summary": {s: summarize(v) for s, v in losses.items()},
        "per_sequence": {s: {n: v.tolist() for n, v in d.items()} for s, d in losses.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for stream, summary in report["summary"].items():
        print(f"\n{stream} ({summary['sequences']} sequences)")
        for pair, r in summary["pairs"].items():
            print(f"  {pair:>12s}: {r['mean_difference']:+.4f} ± {r['paired_se']:.4f} (paired SE)")


if __name__ == "__main__":
    main()
