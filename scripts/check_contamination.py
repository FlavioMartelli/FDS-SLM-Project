"""Benchmark contamination check for the Track F Italian training split.

Collects word n-grams from every evaluation item of the chosen lm-eval tasks (prompt
text + each answer choice, at the pinned dataset revisions used by
scripts/evaluate_italian.py) and scans the Italian training documents for them.

An item is flagged when any of its n-grams occurs in a training document
(n = 13 words; items with 8-12 words use n = 8; shorter items are reported as
"too short to check"). Text is lower-cased and reduced to letter/digit words.
Outputs per-task counts, examples, and the ids of training documents that contain a
flagged n-gram, so they can be excluded with prepare_italian.py --exclude-ids.
"""
from __future__ import annotations

import argparse
import gzip
import json
from multiprocessing import Pool
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != ROOT / "scripts"]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_italian  # noqa: E402  (pinned dataset loader, task defaults)
sys.path.pop(0)

WORD = re.compile(r"[^\W_]+", re.UNICODE)
N_LONG, N_SHORT = 13, 8
_NGRAMS: dict[int, set[str]] = {}


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def ngrams(tokens: list[str], n: int) -> set[str]:
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def iter_tasks(task_dict):
    for name, value in task_dict.items():
        if isinstance(value, dict):
            yield from iter_tasks(value)
        else:
            yield getattr(name, "group_name", name) if not isinstance(name, str) else name, value


def item_strings(task, doc) -> list[str]:
    context = task.doc_to_text(doc)
    context = context if isinstance(context, str) else ""
    try:
        choices = task.doc_to_choice(doc)
    except Exception:  # noqa: BLE001 - tasks without choices
        choices = []
    if not choices:
        target = task.doc_to_target(doc)
        choices = [target] if isinstance(target, str) else []
    return [f"{context} {c}" for c in choices if isinstance(c, str)] or [context]


def collect_benchmark_ngrams(task_names, limit):
    from lm_eval.tasks import TaskManager, get_task_dict
    import datasets

    datasets.load_dataset = evaluate_italian.pinned_load_dataset
    tasks = dict(iter_tasks(get_task_dict(task_names, TaskManager())))
    index: dict[int, dict[str, set]] = {N_LONG: {}, N_SHORT: {}}  # ngram -> {(task, item)}
    summary = {}
    for name, task in sorted(tasks.items()):
        docs = list(task.eval_docs)[:limit] if limit else list(task.eval_docs)
        short = 0
        for i, doc in enumerate(docs):
            grams_by_n = {N_LONG: set(), N_SHORT: set()}
            for text in item_strings(task, doc):
                tokens = words(text)
                if len(tokens) >= N_LONG:
                    grams_by_n[N_LONG] |= ngrams(tokens, N_LONG)
                elif len(tokens) >= N_SHORT:
                    grams_by_n[N_SHORT] |= ngrams(tokens, N_SHORT)
            if not grams_by_n[N_LONG] and not grams_by_n[N_SHORT]:
                short += 1
            for n, grams in grams_by_n.items():
                for g in grams:
                    index[n].setdefault(g, set()).add((name, i))
        summary[name] = {"items": len(docs), "too_short_to_check": short}
    return index, summary


def _init(ngram_sets):
    _NGRAMS.update(ngram_sets)


def _scan(batch):
    hits = []
    for doc_id, text in batch:
        tokens = words(text)
        found = []
        for n, table in _NGRAMS.items():
            for i in range(len(tokens) - n + 1):
                g = " ".join(tokens[i:i + n])
                if g in table:
                    found.append(g)
        if found:
            hits.append((doc_id, sorted(set(found))))
    return hits


def batches(path: Path, size: int):
    batch = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream):
            if line.strip():
                record = json.loads(line)
                batch.append((record.get("id") or f"line:{line_no}", record["text"]))
                if len(batch) == size:
                    yield batch
                    batch = []
    if batch:
        yield batch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split-dir", type=Path, required=True, help="split_italian.py output directory")
    parser.add_argument("--split", default="train")
    parser.add_argument("--tasks", nargs="+",
                        default=evaluate_italian.DEFAULT_TASKS + ["evalita-mp_mc", "belebele_ita_Latn"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-items", type=int, default=None, help="Functional check only")
    args = parser.parse_args()

    index, summary = collect_benchmark_ngrams(args.tasks, args.limit_items)
    print({n: len(t) for n, t in index.items()}, "benchmark n-grams", flush=True)
    sets = {n: set(t) for n, t in index.items()}
    path = args.split_dir / f"{args.split}.jsonl.gz"
    hits = []
    with Pool(args.workers, initializer=_init, initargs=(sets,)) as pool:
        for i, part in enumerate(pool.imap(_scan, batches(path, 2000)), 1):
            hits.extend(part)
            if i % 50 == 0:
                print(f"scanned {i * 2000:,} documents, {len(hits):,} with matches", flush=True)

    flagged: dict[str, dict] = {}
    for doc_id, grams in hits:
        for g in grams:
            n = len(g.split())
            for task, item in index[n][g]:
                entry = flagged.setdefault(task, {}).setdefault(str(item), {"train_docs": set(), "ngrams": set()})
                entry["train_docs"].add(doc_id)
                entry["ngrams"].add(g)
    report = {"split_dir": str(args.split_dir), "split": args.split, "n_long": N_LONG, "n_short": N_SHORT,
              "tasks": {}, "train_documents_with_matches": sorted({d for d, _ in hits})}
    for task, info in summary.items():
        items = flagged.get(task, {})
        report["tasks"][task] = {
            **info,
            "flagged_items": len(items),
            "flagged_fraction": len(items) / info["items"] if info["items"] else None,
            "examples": [{"item": k, "ngrams": sorted(v["ngrams"])[:3], "train_docs": sorted(v["train_docs"])[:5]}
                         for k, v in list(items.items())[:10]],
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for task, info in report["tasks"].items():
        print(f"{task:45s} items {info['items']:6d}  flagged {info['flagged_items']:5d}  "
              f"too-short {info['too_short_to_check']:5d}")
    print(f"training documents with any match: {len(report['train_documents_with_matches']):,}")


if __name__ == "__main__":
    main()
