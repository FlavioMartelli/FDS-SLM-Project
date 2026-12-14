"""
This is a deliberate new training stage, not a resume of the base run:
  * only the base *model weights* are loaded (hash-checked); the base optimizer,
    loader and RNG state are discarded and a fresh MuonAdamW is created;
  * the schedule is warmup -> stable -> linear decay to zero over --train-tokens;
  * each microbatch comes from the Italian train stream or, optionally, from an
    English replay stream following a fixed, logged --replay-pattern;
  * evaluation reports Italian dev CE / bits-per-byte and the frozen English L2 CE 
  before the first update and every --eval-interval updates.

Token streams are consumed sequentially and never wrapped: the run refuses to start
if a stream is too short for the scheduled exposures. Resume (--resume) only accepts
checkpoints written by this script with an identical schedule and data.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

from italian_data import FILES, load_italian_metadata, metadata_fingerprint, target_bytes, token_byte_lengths
from model import MiniPLE, MiniPLEConfig
from train import (
    MemmapTokenLoader, autocast_context, choose_device, choose_dtype, evaluate, load_metadata,
    log_metrics, make_optimizer, sha256_file, validate_prepared_data, wsd_lr,
)
from validation_reference import VALIDATION_TOKENS, verify_validation_reference

ROOT = Path(__file__).resolve().parent
STAGE = "italian_continued_pretraining"
CHECKPOINT_VERSION = 1
REFERENCE_PARAMETERS = 146_496_016


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-checkpoint", type=Path, default=ROOT / "baselines/50b/final_l3_mix.pt")
    p.add_argument("--expected-base-sha256", default=None,
                   help="Required unless the base is listed in baselines/manifest.json")
    p.add_argument("--data-dir", type=Path, required=True, help="Output of prepare_italian.py")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--english-validation-dir", type=Path, default=ROOT / "baselines/validation")
    p.add_argument("--replay-data-dir", type=Path, default=ROOT / "data/ultrafineweb_3b",
                   help="Prepared English corpus; read only when --replay-pattern contains E")
    p.add_argument("--replay-file", default="stage1_l2.bin")
    p.add_argument("--replay-pattern", default="I",
                   help="Per-microbatch source cycle, I=Italian, E=English replay (e.g. IIIIE = 20%% replay). "
                        "Its length must divide --grad-accum so every update has the same mixture.")

    p.add_argument("--train-tokens", type=int, required=True,
                   help="Requested adaptation budget (Italian + replay); floored to whole updates")
    p.add_argument("--micro-batch", type=int, default=4, help="Tokens per microbatch = --micro-batch * --seq-len")
    p.add_argument("--grad-accum", type=int, default=20)
    p.add_argument("--seq-len", type=int, default=2048)

    p.add_argument("--lr", type=float, default=3e-4, help="AdamW peak LR (embeddings, norms, sinks)")
    p.add_argument("--muon-lr", type=float, default=4e-4, help="Muon peak LR (hidden matrices)")
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument("--warmup-tokens", type=int, default=16_384_000)
    p.add_argument("--decay-fraction", type=float, default=0.2,
                   help="Final fraction of updates with linear decay to zero")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)

    p.add_argument("--eval-interval", type=int, default=100, help="Updates between evaluations")
    p.add_argument("--eval-sequences", type=int, default=128, help="Italian dev sequences per evaluation")
    p.add_argument("--english-eval-sequences", type=int, default=128,
                   help="Frozen English L2 sequences per evaluation; ignored if --replay-pattern contains no E")
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--save-interval", type=int, default=250, help="Overwrite latest.pt every N updates")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--stop-after-steps", type=int, default=0,
                   help="Pilot/probe only: save latest.pt and exit after N updates in this process")

    p.add_argument("--attn", choices=["auto", "flash", "sdpa"], default="auto")
    p.add_argument("--loss-backend", choices=["auto", "torch", "liger", "chunked"], default="auto")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-mode", choices=["default", "max-autotune", "max-autotune-no-cudagraphs"],
                   default="max-autotune-no-cudagraphs")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--ce-chunk-size", type=int, default=2048)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--resume", type=Path, default=None, help="latest.pt of an interrupted run of this script")
    args = p.parse_args(argv)

    for name in ("train_tokens", "micro_batch", "grad_accum", "seq_len", "eval_sequences",
                 "english_eval_sequences", "eval_batch", "log_interval", "ce_chunk_size"):
        if getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("eval_interval", "save_interval", "stop_after_steps", "warmup_tokens"):
        if getattr(args, name) < 0:
            p.error(f"--{name.replace('_', '-')} must be non-negative")
    if not args.replay_pattern or set(args.replay_pattern) - {"I", "E"} or "I" not in args.replay_pattern:
        p.error("--replay-pattern must use only I/E and contain at least one I")
    if args.grad_accum % len(args.replay_pattern):
        p.error("--replay-pattern length must divide --grad-accum")
    if not 0.0 < args.decay_fraction <= 1.0:
        p.error("--decay-fraction must be in (0, 1]")
    return args


class ReplayMixture:
    """Deterministic per-microbatch cycle over Italian (I) and English replay (E) streams."""

    def __init__(self, pattern: str, loaders: dict[str, MemmapTokenLoader]):
        self.pattern = pattern
        self.loaders = loaders
        self.index = 0

    def next_batch(self):
        name = self.pattern[self.index % len(self.pattern)]
        self.index += 1
        return self.loaders[name].next_batch()

    def state_dict(self) -> dict[str, Any]:
        return {"index": self.index, "pattern": self.pattern,
                "loaders": {k: v.state_dict() for k, v in self.loaders.items()}}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["pattern"] != self.pattern or set(state["loaders"]) != set(self.loaders):
            raise ValueError("Resume replay pattern/source mismatch")
        self.index = int(state["index"])
        for name, loader_state in state["loaders"].items():
            self.loaders[name].load_state_dict(loader_state)


def expected_base_sha256(path: Path, explicit: str | None) -> str:
    if explicit:
        return explicit.lower()
    manifest = json.loads((ROOT / "baselines/manifest.json").read_text())
    try:
        key = path.resolve().relative_to((ROOT / "baselines").resolve()).as_posix()
    except ValueError:
        key = None
    if key not in manifest:
        raise ValueError(f"{path} is not in baselines/manifest.json; pass --expected-base-sha256")
    return manifest[key]["sha256"]


def build_schedule(args, it_meta, replay_meta, dtype) -> dict[str, Any]:
    tokens_per_microbatch = args.micro_batch * args.seq_len
    tokens_per_step = tokens_per_microbatch * args.grad_accum
    total_steps = args.train_tokens // tokens_per_step
    if total_steps < 2:
        raise ValueError(f"--train-tokens must cover at least two updates of {tokens_per_step:,} tokens")
    decay_steps = max(1, round(total_steps * args.decay_fraction))
    stable_end = total_steps - decay_steps
    warmup_steps = max(1, math.ceil(args.warmup_tokens / tokens_per_step))
    if warmup_steps > stable_end:
        raise ValueError("Warmup must finish before the decay starts; reduce --warmup-tokens or --decay-fraction")
    cycles = args.grad_accum // len(args.replay_pattern)
    it_micro = args.replay_pattern.count("I") * cycles
    en_micro = args.replay_pattern.count("E") * cycles
    fingerprint = {"italian": metadata_fingerprint(it_meta)}
    if replay_meta is not None:
        fingerprint["english_replay"] = metadata_fingerprint(replay_meta)
    return {
        "stage": STAGE,
        "data_fingerprint": fingerprint,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "seq_len": args.seq_len,
        "tokens_per_step": tokens_per_step,
        "italian_tokens_per_step": it_micro * tokens_per_microbatch,
        "english_replay_tokens_per_step": en_micro * tokens_per_microbatch,
        "replay_pattern": args.replay_pattern,
        "replay_file": args.replay_file if en_micro else None,
        "total_steps": total_steps,
        "total_scheduled_tokens": total_steps * tokens_per_step,
        "warmup_steps": warmup_steps,
        "stable_end_step": stable_end,
        "decay_steps": decay_steps,
        "lr": args.lr,
        "muon_lr": args.muon_lr,
        "weight_decay": args.weight_decay,
        "betas": [args.beta1, args.beta2],
        "grad_clip": args.grad_clip,
        "softmax": "full vocabulary (no sampled softmax)",
        "dtype": str(dtype),
        "seed": args.seed,
        "eval": {"italian_dev_sequences": args.eval_sequences,
                 "english_l2_sequences": args.english_eval_sequences,
                 "interval_steps": args.eval_interval},
    }


def save_checkpoint(path: Path, raw_model, optimizer, scaler, step: int, mixture: ReplayMixture,
                    args, schedule, lineage) -> None:
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "stage": STAGE,
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,  # last completed update index, as in train.py
        "loader_states": mixture.state_dict(),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "schedule": schedule,
        "lineage": lineage,
        "model_config": asdict(raw_model.cfg),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng"] = torch.cuda.get_rng_state_all()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def main(argv=None):
    args = parse_args(argv)
    if args.resume is None and (args.out_dir / "metrics.jsonl").exists():
        raise FileExistsError(f"{args.out_dir} already contains a run; use a fresh --out-dir or --resume")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)

    # ---- data -----------------------------------------------------------------
    it_meta = load_italian_metadata(args.data_dir, verify_hashes=("train", "dev"))
    byte_lengths = token_byte_lengths(args.data_dir / "tokenizer.json")
    en_val_path = args.english_validation_dir / "val_l2.bin"
    verify_validation_reference(en_val_path, VALIDATION_TOKENS)
    replay_meta = None
    if "E" in args.replay_pattern:
        replay_meta = load_metadata(args.replay_data_dir)
        validate_prepared_data(args.replay_data_dir, replay_meta)
    schedule = build_schedule(args, it_meta, replay_meta, dtype)
    total_steps = schedule["total_steps"]

    def stream(path: Path, batch: int, seed_offset: int) -> MemmapTokenLoader:
        return MemmapTokenLoader(path, batch, args.seq_len, device, args.seed + seed_offset)

    loaders = {"I": stream(args.data_dir / FILES["train"], args.micro_batch, 10)}
    if replay_meta is not None:
        loaders["E"] = stream(args.replay_data_dir / args.replay_file, args.micro_batch, 20)
    for name, per_step in (("I", schedule["italian_tokens_per_step"]),
                           ("E", schedule["english_replay_tokens_per_step"])):
        if per_step:
            need = total_steps * per_step + 1
            have = len(loaders[name].tokens)
            if have < need:
                raise ValueError(
                    f"{loaders[name].path} has {have:,} tokens but the schedule needs {need:,} without "
                    "repetition. Prepare more data or reduce --train-tokens; streams are never wrapped.")
    mixture = ReplayMixture(args.replay_pattern, loaders)
    it_dev = stream(args.data_dir / FILES["dev"], args.eval_batch, 30)
    en_val = stream(en_val_path, args.eval_batch, 40)
    if args.english_eval_sequences * args.seq_len + 1 > len(en_val.tokens):
        raise ValueError("Frozen English validation is too short for --english-eval-sequences")
    dev_bytes = target_bytes(it_dev.path, args.eval_sequences, args.seq_len, byte_lengths)

    # ---- model ----------------------------------------------------------------
    ckpt = None
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ckpt.get("stage") != STAGE or ckpt.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise ValueError("--resume only accepts latest.pt written by adapt_italian.py; "
                             "start adaptation from a base model with --base-checkpoint")
        for key, value in schedule.items():
            if ckpt["schedule"].get(key) != value:
                raise ValueError(f"Resume schedule/data mismatch for {key}: "
                                 f"checkpoint={ckpt['schedule'].get(key)!r}, current={value!r}")
        lineage = ckpt["lineage"]
        if lineage["base_sha256"] != expected_base_sha256(args.base_checkpoint, args.expected_base_sha256):
            raise ValueError("Resume lineage names a different base checkpoint")
        cfg = MiniPLEConfig.from_checkpoint(ckpt["model_config"])
        state_dict = ckpt["model"]
    else:
        expected = expected_base_sha256(args.base_checkpoint, args.expected_base_sha256)
        actual = sha256_file(args.base_checkpoint)
        if actual != expected:
            raise ValueError(f"Base checkpoint SHA256 mismatch: expected {expected}, got {actual}")
        # Only load instructor-provided or self-produced checkpoints: they use pickle.
        base = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
        cfg = MiniPLEConfig.from_checkpoint(base["model_config"])
        base_steps = int(base["step"]) + 1
        base_tps = int(base["schedule"]["tokens_per_step"])
        lineage = {
            "stage": STAGE,
            "base_checkpoint": str(args.base_checkpoint),
            "base_sha256": actual,
            "base_completed_steps": base_steps,
            "base_tokens_per_step": base_tps,
            "inherited_training_tokens": base_steps * base_tps,
            "initialization": "base model weights only; fresh optimizer, schedule, loaders and RNG",
        }
        state_dict = base["model"]
        del base
    if cfg.vocab_size != 32_768 or args.seq_len > cfg.max_seq_len:
        raise ValueError("Base model must use the 32,768 vocabulary and support --seq-len")
    cfg.attn_backend = args.attn
    cfg.loss_backend = args.loss_backend
    cfg.gradient_checkpointing = args.grad_checkpointing
    cfg.ce_chunk_size = args.ce_chunk_size
    raw_model = MiniPLE(cfg)
    raw_model.load_state_dict(state_dict, strict=True)
    del state_dict
    raw_model.to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    print(f"device {device}; dtype {dtype}; parameters {n_params:,} (all trainable)")
    if n_params != REFERENCE_PARAMETERS:
        print(f"note: parameter count differs from the {REFERENCE_PARAMETERS:,} reference model")

    optimizer = make_optimizer(raw_model, args, device)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda" and dtype == torch.float16))
    start_step = 0
    if ckpt is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        mixture.load_state_dict(ckpt["loader_states"])
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        np.random.set_state(ckpt["numpy_rng"])
        random.setstate(ckpt["python_rng"])
        if device.type == "cuda" and "cuda_rng" in ckpt:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        start_step = int(ckpt["step"]) + 1
        del ckpt
        print(f"resumed {args.resume} at update {start_step:,}/{total_steps:,}")

    print(json.dumps({"schedule": schedule, "lineage": lineage}, indent=2))
    model = torch.compile(raw_model, mode=args.compile_mode, dynamic=False) if args.compile else raw_model

    def run_eval(step: int) -> None:
        t0 = time.perf_counter()
        it_loss = evaluate(raw_model, it_dev, args.eval_sequences, device, dtype)
        en_loss = evaluate(raw_model, en_val, args.english_eval_sequences, device, dtype)
        it_targets = args.eval_sequences * args.seq_len
        it_bpb = it_loss * it_targets / (math.log(2) * dev_bytes)
        tokens = step * schedule["tokens_per_step"]
        common = dict(step=step, tokens=tokens, italian_tokens=step * schedule["italian_tokens_per_step"],
                      english_replay_tokens=step * schedule["english_replay_tokens_per_step"],
                      full_vocabulary=True)
        log_metrics(args.out_dir, "validation_it", split="italian_dev", loss=it_loss,
                    perplexity=math.exp(min(it_loss, 20)), bits_per_byte=it_bpb,
                    sequences=args.eval_sequences, target_bytes=dev_bytes, **common)
        # Event name "validation" keeps loss_plots.py working for English retention.
        log_metrics(args.out_dir, "validation", split="english_l2_frozen", loss=en_loss,
                    perplexity=math.exp(min(en_loss, 20)), sequences=args.english_eval_sequences, **common)
        print(f"  eval @ {step:,}: italian dev CE {it_loss:.4f} (bpb {it_bpb:.4f}) | "
              f"english L2 CE {en_loss:.4f} | {time.perf_counter() - t0:.1f}s", flush=True)

    log_metrics(args.out_dir, "start", step=start_step, total_steps=total_steps,
                resume=str(args.resume) if args.resume else None, parameters=n_params,
                args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                model_config=asdict(cfg), schedule=schedule, lineage=lineage,
                torch_version=torch.__version__,
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    if start_step == 0:
        run_eval(0)  # the unmodified base model under identical evaluation

    raw_model.train()
    optimizer.zero_grad(set_to_none=True)
    recent_loss = torch.zeros((), device=device, dtype=torch.float32)
    recent_steps, window_tokens, window_start = 0, 0, time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    steps_this_process = 0
    for step in range(start_step, total_steps):
        lr_factor = wsd_lr(step, total_steps, schedule["stable_end_step"], 1.0, schedule["warmup_steps"])
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr_factor
        optimizer.record_diagnostics = (step + 1) % args.log_interval == 0 or step == start_step

        loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        for _ in range(args.grad_accum):
            x, y = mixture.next_batch()
            with autocast_context(device, dtype):
                loss = model(x, y) / args.grad_accum
            loss_accum.add_(loss.detach().float())
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            raw_model.parameters(), args.grad_clip, foreach=(device.type == "cuda"), error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        recent_loss.add_(loss_accum)
        recent_steps += 1
        window_tokens += schedule["tokens_per_step"]
        done = step + 1
        steps_this_process += 1

        if done % args.log_interval == 0 or step == start_step:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - window_start
            avg = float((recent_loss / recent_steps).item())
            mem = {}
            if device.type == "cuda":
                mem = {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                       "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
                physical = torch.cuda.get_device_properties(device).total_memory
                if torch.cuda.max_memory_reserved() > physical:
                    # On Windows/WSL the driver can silently page VRAM to system RAM
                    # ("sysmem fallback"), making training ~100x slower instead of failing.
                    raise RuntimeError(
                        f"Peak reserved {mem['peak_reserved_gib']:.1f} GiB exceeds the GPU's "
                        f"{physical / 2**30:.1f} GiB: reduce --micro-batch (raise --grad-accum) or use "
                        "--grad-checkpointing. On WSL also set the NVIDIA 'CUDA - Sysmem Fallback "
                        "Policy' to 'Prefer No Sysmem Fallback'.")
            print(f"step {done:6d}/{total_steps} | tokens {done * schedule['tokens_per_step'] / 1e6:8.1f}M | "
                  f"loss {avg:.4f} | lr x{lr_factor:.3f} | grad {float(grad_norm):.2f} | "
                  f"{window_tokens / max(elapsed, 1e-9):,.0f} tok/s"
                  + (f" | peak {mem['peak_allocated_gib']:.2f}/{mem['peak_reserved_gib']:.2f} GiB" if mem else ""),
                  flush=True)
            log_metrics(args.out_dir, "train", step=done, tokens=done * schedule["tokens_per_step"],
                        italian_tokens=done * schedule["italian_tokens_per_step"],
                        english_replay_tokens=done * schedule["english_replay_tokens_per_step"],
                        stage=STAGE, loss=avg, averaged_steps=recent_steps, lr_factor=lr_factor,
                        lr=optimizer.param_groups[1]["lr"], muon_lr=optimizer.param_groups[0]["lr"],
                        grad_norm=float(grad_norm), tokens_per_second=window_tokens / max(elapsed, 1e-9),
                        candidate_min=cfg.vocab_size, candidate_max=cfg.vocab_size,
                        **mem, **optimizer.diagnostics())
            recent_loss.zero_()
            recent_steps, window_tokens, window_start = 0, 0, time.perf_counter()

        if (args.eval_interval and done % args.eval_interval == 0) or done == total_steps:
            run_eval(done)
        stop = args.stop_after_steps and steps_this_process >= args.stop_after_steps and done < total_steps
        if (args.save_interval and done % args.save_interval == 0) or stop:
            save_checkpoint(args.out_dir / "latest.pt", raw_model, optimizer, scaler, step, mixture,
                            args, schedule, lineage)
        if stop:
            log_metrics(args.out_dir, "stopped", step=done, tokens=done * schedule["tokens_per_step"],
                        reason="--stop-after-steps", checkpoint=str(args.out_dir / "latest.pt"))
            print(f"stopped after {steps_this_process} updates; resume with --resume {args.out_dir / 'latest.pt'}")
            return

    final = args.out_dir / "final_italian.pt"
    save_checkpoint(final, raw_model, optimizer, scaler, total_steps - 1, mixture, args, schedule, lineage)
    log_metrics(args.out_dir, "complete", step=total_steps, tokens=schedule["total_scheduled_tokens"],
                italian_tokens=total_steps * schedule["italian_tokens_per_step"],
                english_replay_tokens=total_steps * schedule["english_replay_tokens_per_step"],
                checkpoint=str(final), checkpoint_sha256=sha256_file(final))
    print(f"saved {final}")


if __name__ == "__main__":
    main()
