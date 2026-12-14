"""Fixed-prompt continuations for Track F checkpoints (representative outputs and errors).

Every checkpoint gets the same disclosed prompts and settings:
  * greedy decoding (temperature 0), deterministic;
  * one sampled continuation: temperature 0.8, top-k 20, top-p 0.95, torch seed 1337 reset
    before every prompt so results do not depend on prompt order.
The prompts are written here, before looking at any output, and include two English prompts to
show retention. Outputs are examples for qualitative error analysis, not a metric.

    python scripts/sample_italian.py --checkpoint base=baselines/50b/final_l3_mix.pt \
        --checkpoint A=runs/it_cpt_1b_A_it/final_italian.pt --out reports/track_f/samples
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference import KVGenerator  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from tokenizer_utils import load_fixed_nanochat_tokenizer  # noqa: E402
from train import sha256_file  # noqa: E402

PROMPTS = (
    ("it_fact", "La capitale d'Italia è"),
    ("it_narrative", "Ieri sera sono andato al ristorante con i miei amici e"),
    ("it_recipe", "Per preparare una buona pasta alla carbonara servono"),
    ("it_history", "Il Rinascimento fu un periodo"),
    ("it_agreement", "Le ragazze che ho incontrato ieri erano molto"),
    ("it_formal", "Gentile cliente, la informiamo che"),
    ("en_fact", "The capital of France is"),
    ("en_narrative", "Yesterday I went to the store and"),
)
SETTINGS = (("greedy", dict(temperature=0.0, top_k=0, top_p=1.0)),
            ("sampled_t0.8", dict(temperature=0.8, top_k=20, top_p=0.95)))
SEED = 1337


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--tokenizer-dir", type=Path, default=ROOT / "baselines/validation")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--out", type=Path, required=True, help="Output prefix (.json and .md are added)")
    args = p.parse_args()
    if not torch.cuda.is_available():
        p.error("Generation requires CUDA and FlashAttention")
    torch.set_float32_matmul_precision("high")
    tokenizer, _ = load_fixed_nanochat_tokenizer(args.tokenizer_dir)
    bos = tokenizer.token_to_id("<|bos|>")

    results = {}
    hashes = {}
    for spec in args.checkpoint:
        name, _, path = spec.partition("=")
        if not path:
            p.error(f"--checkpoint expects NAME=PATH, got {spec!r}")
        hashes[name] = sha256_file(Path(path))
        # Only load instructor-provided or self-produced checkpoints: they use pickle.
        state = torch.load(path, map_location="cpu", weights_only=False)
        cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
        cfg.attn_backend = "flash"
        cfg.gradient_checkpointing = False
        model = MiniPLE(cfg)
        model.load_state_dict(state["model"], strict=True)
        del state
        model.to(device="cuda", dtype=torch.bfloat16).eval()
        results[name] = {}
        for key, prompt in PROMPTS:
            ids = [bos] + tokenizer.encode(prompt, add_special_tokens=False).ids
            inputs = torch.tensor([ids], device="cuda", dtype=torch.long)
            results[name][key] = {}
            for setting, kw in SETTINGS:
                torch.manual_seed(SEED)
                gen = KVGenerator(model, 1, compile_decode=False, cuda_graph=False, **kw)
                gen.prepare()
                row = gen.generate(inputs, args.max_new_tokens)[0].cpu().tolist()
                if bos in row:  # the model started a new document: stop there
                    row = row[:row.index(bos)]
                results[name][key][setting] = tokenizer.decode(row, skip_special_tokens=False)
        print(f"{name}: done", flush=True)
        del model
        torch.cuda.empty_cache()

    meta = {"prompts": dict(PROMPTS), "settings": {k: v for k, v in SETTINGS}, "seed": SEED,
            "max_new_tokens": args.max_new_tokens, "decode": "KVGenerator, bf16, no compile, no CUDA graph",
            "checkpoints": {n: {"path": s.partition("=")[2], "sha256": hashes[n]}
                            for n, s in zip(results, args.checkpoint)}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps({"meta": meta, "outputs": results},
                                                        indent=2, ensure_ascii=False) + "\n")
    lines = ["# Track F fixed-prompt samples", "",
             f"Settings: greedy, and sampled (temperature 0.8, top-k 20, top-p 0.95, seed {SEED} per prompt); "
             f"{args.max_new_tokens} new tokens; generation stops at a new `<|bos|>`. Prompts fixed in "
             "`scripts/sample_italian.py` before any output was seen.", ""]
    for key, prompt in PROMPTS:
        lines += [f"## `{key}`: {prompt}", ""]
        for setting, _ in SETTINGS:
            lines += [f"**{setting}**", ""]
            for name in results:
                text = results[name][key][setting].replace("\n", " ⏎ ")
                lines.append(f"- **{name}**: _{prompt}_ →{text}")
            lines.append("")
    args.out.with_suffix(".md").write_text("\n".join(lines))
    print(f"wrote {args.out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
