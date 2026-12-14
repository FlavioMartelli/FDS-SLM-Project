"""Zero-shot Italian likelihood benchmarks for a MiniPLE checkpoint (Track F).

Reuses the course multiple-choice harness from scripts/evaluate.py unchanged (same
tokenizer, BOS convention, BF16 scoring and continuation log-likelihoods) and runs
Italian tasks from the pinned lm-evaluation-harness. Every Hugging Face dataset is
forced to a pinned revision; an unpinned dataset aborts the run.

Default suite (all log-likelihood scored, no generation):
  native Italian:      multiblimp_ita (grammatical minimal pairs),
                       global_piqa_nonparallel_cloze_ita_latn (culturally specific PIQA)
  translated from EN:  xcopa_it, hellaswag_it, arc_it, lambada_openai_mt_it
Optional:              evalita-mp_mc (native Evalita-LLM multiple-choice tasks, 6 prompts each),
                       belebele_ita_Latn, global_piqa_parallel_cloze_ita_latn, m_mmlu_it

Report acc and acc_norm under their own names. Translated tasks alone do not establish
broad Italian ability; keep the native tasks in every comparison.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from importlib import metadata as md

import datasets
import torch

ROOT = Path(__file__).resolve().parents[1]
# scripts/evaluate.py would shadow the Hugging Face `evaluate` package used by some
# lm-eval metrics (e.g. Evalita); the course harness is loaded by file path instead.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != ROOT / "scripts"]
sys.path.insert(0, str(ROOT))
from validation_reference import sha256_file  # noqa: E402

DEFAULT_TASKS = [
    "multiblimp_ita",
    "global_piqa_nonparallel_cloze_ita_latn",
    "xcopa_it",
    "hellaswag_it",
    "arc_it",
    "lambada_openai_mt_it",
]
OPTIONAL_TASKS = ["evalita-mp_mc", "belebele_ita_Latn", "global_piqa_parallel_cloze_ita_latn", "m_mmlu_it"]
NATIVE_TASK_PREFIXES = ("multiblimp_ita", "global_piqa_nonparallel", "evalita-mp")

# Resolved on 2026-12-07 with huggingface_hub.HfApi().dataset_info(repo).sha.
PINNED_REVISIONS = {
    "jumelet/multiblimp": "de923efa8d2483d6b13364ee68e65308e990a991",
    "mrlbenchmarks/global-piqa-nonparallel": "7394a871c9257746234b2f189bc585734862aa18",
    "mrlbenchmarks/global-piqa-parallel": "30377478a7bff8ae4a93ddcc3e27ab19dd2a5da9",
    "cambridgeltl/xcopa": "042f78955ba48e6404616762fa6e05e839c3907a",
    "alexandrainst/m_hellaswag": "9d31dc982bd6285e081e3e3136332a38b9c1d7b7",
    "alexandrainst/m_arc": "69b0991ee606079105c4f9e271bcc1fef0014e03",
    "alexandrainst/m_mmlu": None,  # resolve and pin before using m_mmlu_it
    "EleutherAI/lambada_openai": "900124bf3b8235c6daf21033af9948b3f07346c4",
    "facebook/belebele": "c8e56b6fb6e58e7000e648ffb8828375ac7c059b",
    "evalitahf/faq": "c78458ff3e660c06db8175550183cbe3febc39ae",
    "evalitahf/hatespeech_detection": "59dd5c4518ef9c88ff9a04d1cca913f9214d9d1f",
    "evalitahf/sentiment_analysis": "857e8f37991fbad7166846fa650bd03190bc2437",
    "evalitahf/textual_entailment": "0a8682cc9db5e906374d79cc218b92dac04d7567",
    "evalitahf/word_in_context": "405129892e8645000ed01e5f0fa8c463da272eb2",
    "evalitahf/admission_test": "5643f1e8957acc5cce096ff5ddae1fee1919641f",
    "evalitahf/entity_recognition": "c5a28fef8d179e8be710de455284f811c606d682",
    "evalitahf/lexical_substitution": "4aadf3df7f2191cf7dc999cd0b22573860501ee0",
    "evalitahf/relation_extraction": "eac6fc6540a6bba43c94f8edbcf6a44a6d1dfc00",
    "evalitahf/summarization-fp": "8d7267a973c57265f1ebfa0aebc5a755c05cc175",
    "ARTeLab/fanpage": "85a9f48851dbc52f1c7aa27c4376ab69d27e15b8",
    "silvia-casola/WITS": "24b1ead0d5b681ab6350c049a5b6720bfddf384c",
}

LOADED: list[dict] = []
_original_load_dataset = datasets.load_dataset


def pinned_load_dataset(path=None, *args, **kwargs):
    revision = PINNED_REVISIONS.get(path)
    if revision is None:
        raise RuntimeError(f"Dataset {path!r} has no pinned revision in scripts/evaluate_italian.py; "
                           "resolve its commit SHA and add it before reporting scores.")
    if kwargs.get("revision") not in (None, revision):
        raise RuntimeError(f"Task requested revision {kwargs['revision']} for {path}, pinned {revision}")
    kwargs["revision"] = revision
    LOADED.append({"path": path, "name": kwargs.get("name") or (args[0] if args else None),
                   "revision": revision})
    return _original_load_dataset(path, *args, **kwargs)


def load_course_harness():
    """Import scripts/evaluate.py under a private name (avoids shadowing HF `evaluate`)."""
    spec = importlib.util.spec_from_file_location("miniple_course_harness", ROOT / "scripts/evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "baselines/validation",
                        help="Directory with the frozen tokenizer.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Functional check only; omit for reported scores")
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS,
                        help=f"Default: {' '.join(DEFAULT_TASKS)}. Optional: {' '.join(OPTIONAL_TASKS)}")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")

    datasets.load_dataset = pinned_load_dataset
    harness = load_course_harness()
    torch.set_float32_matmul_precision("high")
    model = harness.MiniPLEHarness(args.checkpoint, args.data_dir, args.batch_size)
    manager = harness.TaskManager()
    unknown = [t for t in args.tasks if t not in manager.all_tasks]
    if unknown:
        parser.error(f"Unknown lm-eval tasks: {unknown}")
    result = harness.simple_evaluate(
        model=model, tasks=args.tasks, task_manager=manager, num_fewshot=0,
        batch_size=args.batch_size, limit=args.limit,
        random_seed=0, numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234,
    )
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "step": model.step,
        "zero_shot": True,
        "limit": args.limit,
        "status": "functional check only (--limit)" if args.limit else "full task sets",
        "tasks": args.tasks,
        "native_italian_tasks": [t for t in args.tasks if t.startswith(NATIVE_TASK_PREFIXES)],
        "datasets_loaded": [dict(t) for t in {tuple(sorted(d.items())) for d in LOADED}],
        "lm_eval_version": md.version("lm_eval"),
        "truncated_requests": model.truncated,
        "results": result["results"],
        "groups": result.get("groups"),
        "n_samples": result.get("n-samples"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report["results"], indent=2, default=str))


if __name__ == "__main__":
    main()
