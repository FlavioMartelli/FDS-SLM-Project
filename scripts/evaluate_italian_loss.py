"""Italian held-out next-token CE and bits-per-byte for a MiniPLE checkpoint (Track F).

Scores the first --sequences x 2048 targets of it_dev.bin or it_test.bin produced by
prepare_italian.py, using the trainer's own full-vocabulary evaluate() routine. Keep
the test split untouched until the final comparison; make decisions on dev.

Bits-per-byte = sum of target CE (nats) / (ln 2 x UTF-8 bytes of those targets); BOS
targets contribute loss but no bytes. With the frozen tokenizer, token CE is also
directly comparable between the base and adapted models.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from italian_data import FILES, load_italian_metadata, target_bytes, token_byte_lengths  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from train import MemmapTokenLoader, choose_device, choose_dtype, evaluate, sha256_file  # noqa: E402

SEQ_LEN = 2048


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Output of prepare_italian.py")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--sequences", type=int, default=512, help="Number of 2048-token sequences from position 0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    args = parser.parse_args()
    if args.batch_size < 1 or args.sequences < 1:
        parser.error("--batch-size and --sequences must be positive")

    meta = load_italian_metadata(args.data_dir, verify_hashes=(args.split,))
    path = args.data_dir / FILES[args.split]
    byte_lengths = token_byte_lengths(args.data_dir / "tokenizer.json")
    n_bytes = target_bytes(path, args.sequences, SEQ_LEN, byte_lengths)
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    if device.type == "cpu" and dtype != torch.float32:
        parser.error("CPU evaluation supports --dtype auto or fp32")
    torch.set_float32_matmul_precision("high")

    # Only load instructor-provided or self-produced checkpoints: they use pickle.
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    if cfg.vocab_size != 32_768 or cfg.max_seq_len < SEQ_LEN:
        raise ValueError("Requires the 32,768 vocabulary and context >= 2048")
    cfg.attn_backend = "flash" if device.type == "cuda" else "sdpa"
    cfg.loss_backend = "liger" if device.type == "cuda" else "chunked"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    lineage = state.get("lineage")
    stage = state.get("stage", "pretraining (course trainer)")
    completed = int(state["step"]) + 1
    del state
    model.to(device).eval()

    loader = MemmapTokenLoader(path, min(args.batch_size, args.sequences), SEQ_LEN, device, seed=1387)
    loss = evaluate(model, loader, args.sequences, device, dtype)
    if not math.isfinite(loss):
        raise ValueError("Non-finite loss")
    targets = args.sequences * SEQ_LEN
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_stage": stage,
        "checkpoint_completed_updates": completed,
        "lineage": lineage,
        "split": args.split,
        "split_file": path.name,
        "split_sha256": meta["files"][path.name]["sha256"],
        "corpus_metadata_sha256": sha256_file(args.data_dir / "metadata.json"),
        "sequences": args.sequences,
        "sequence_length": SEQ_LEN,
        "targets": targets,
        "target_utf8_bytes": n_bytes,
        "loss": loss,
        "perplexity": math.exp(loss),
        "bits_per_byte": loss * targets / (math.log(2) * n_bytes),
        "full_vocabulary": True,
        "batch_size": loader.batch_size,
        "device": str(device),
        "dtype": str(dtype),
        "attention_backend": cfg.attn_backend,
        "loss_backend": cfg.loss_backend,
        "torch_version": torch.__version__,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("split", "loss", "perplexity", "bits_per_byte", "targets")}, indent=2))


if __name__ == "__main__":
    main()
