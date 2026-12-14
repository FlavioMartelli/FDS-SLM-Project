"""Tokenize the split_italian.py output into packed uint16 streams and measure the tokenizer.

Input:  --split-dir with train/dev/test.jsonl.gz and split_metadata.json.
Output: --out-dir with it_{train,dev,test}.bin, the frozen tokenizer copy and metadata.json.

Every document becomes [<|bos|>] + tokens, exactly the pretraining convention in
prepare_data.py. Splits are separate files, so no document crosses a split. The
tokenizer statistics compare Italian with the frozen English validation stream.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from tokenizers import Tokenizer

from italian_data import FILES, FORMAT, SPLITS, VOCAB_SIZE, token_byte_lengths
from tokenizer_utils import BOS_TOKEN, validate_nanochat_tokenizer
from validation_reference import (
    TOKENIZER_SHA256, VALIDATION_TOKENS, sha256_file, verify_tokenizer_reference,
    verify_validation_reference,
)

ROOT = Path(__file__).resolve().parent
CONTEXT = 2048
PERCENTILES = (5, 25, 50, 75, 95, 99)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tokenizer-json", type=Path, default=ROOT / "baselines/validation/tokenizer.json")
    p.add_argument("--english-validation", type=Path, default=ROOT / "baselines/validation/val_l2.bin",
                   help="Frozen English stream used only for comparative tokenizer statistics")
    p.add_argument("--encode-batch-size", type=int, default=4096)
    p.add_argument("--exclude-ids", type=Path, default=None,
                   help="check_contamination.py report (or a text file of ids) whose documents are dropped")
    return p.parse_args()


class SplitStats:
    """Accumulate tokenizer and document-length statistics for one text collection."""

    def __init__(self, byte_lengths: np.ndarray):
        self.byte_lengths = byte_lengths
        self.documents = 0
        self.chars = 0
        self.bytes = 0
        self.words = 0
        self.tokens = 0  # without BOS
        self.doc_tokens: list[int] = []
        self.token_counts = np.zeros(VOCAB_SIZE, dtype=np.int64)

    def add(self, text: str, ids: list[int]) -> None:
        self.add_text(text, len(ids))
        self.add_counts(np.asarray(ids, dtype=np.int64))

    def add_text(self, text: str, n_tokens: int) -> None:
        self.documents += 1
        self.chars += len(text)
        self.bytes += len(text.encode("utf-8"))
        self.words += len(text.split())
        self.tokens += n_tokens
        self.doc_tokens.append(n_tokens)

    def add_counts(self, ids: np.ndarray) -> None:
        self.token_counts += np.bincount(ids, minlength=VOCAB_SIZE)

    def summary(self) -> dict:
        lengths = np.asarray(self.doc_tokens, dtype=np.int64)
        used = self.token_counts > 0
        single_byte = int(self.token_counts[self.byte_lengths == 1].sum())
        safe = lambda a, b: a / b if b else None  # noqa: E731
        return {
            "documents": self.documents,
            "chars": self.chars,
            "utf8_bytes": self.bytes,
            "whitespace_words": self.words,
            "tokens_without_bos": self.tokens,
            "tokens_with_bos": self.tokens + self.documents,
            "tokens_per_char": safe(self.tokens, self.chars),
            "tokens_per_byte": safe(self.tokens, self.bytes),
            "bytes_per_token": safe(self.bytes, self.tokens),
            "tokens_per_word": safe(self.tokens, self.words),
            "single_byte_token_fraction": safe(single_byte, self.tokens),
            "distinct_token_ids": int(used.sum()),
            "vocabulary_fraction_used": float(used.mean()),
            "doc_tokens": {
                "mean": float(lengths.mean()) if lengths.size else None,
                **{f"p{q}": int(np.percentile(lengths, q)) if lengths.size else None
                   for q in PERCENTILES},
                "max": int(lengths.max()) if lengths.size else None,
                f"fraction_longer_than_{CONTEXT - 1}": (
                    float((lengths > CONTEXT - 1).mean()) if lengths.size else None),
            },
        }


def iter_jsonl_gz(path: Path, excluded: set[str], dropped: list[str]):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream):
            if line.strip():
                record = json.loads(line)
                doc_id = record.get("id") or f"line:{line_no}"
                if doc_id in excluded:
                    dropped.append(doc_id)
                    continue
                yield record["text"]


def load_excluded_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return set(json.loads(text)["train_documents_with_matches"])
    return {line.strip() for line in text.splitlines() if line.strip()}


def batched(iterable, size):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def english_reference_stats(tok: Tokenizer, path: Path, byte_lengths: np.ndarray) -> dict:
    """Same statistics on the frozen English validation stream, split at BOS tokens."""
    verify_validation_reference(path, VALIDATION_TOKENS)
    tokens = np.fromfile(path, dtype=np.uint16).astype(np.int64)
    bos = tok.token_to_id(BOS_TOKEN)
    starts = np.flatnonzero(tokens == bos)
    stats = SplitStats(byte_lengths)
    # Drop the last (possibly truncated) document so only complete documents count.
    for begin, end in zip(starts[:-1], starts[1:]):
        ids = tokens[begin + 1:end].tolist()
        stats.add(tok.decode(ids, skip_special_tokens=False), ids)
    summary = stats.summary()
    summary["source"] = f"{path.name}: complete documents of the frozen English L2 validation stream"
    return summary


def main():
    args = parse_args()
    if args.encode_batch_size <= 0:
        raise ValueError("--encode-batch-size must be positive")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"{args.out_dir} is not empty; choose a fresh directory")
    split_meta_path = args.split_dir / "split_metadata.json"
    split_meta = json.loads(split_meta_path.read_text(encoding="utf-8"))

    # The split files must be exactly the ones described by their metadata.
    for split in SPLITS:
        record = split_meta["split"][split]
        actual = sha256_file(args.split_dir / record["file"])
        if actual != record["sha256"]:
            raise ValueError(f"{record['file']} SHA256 mismatch: metadata={record['sha256']}, file={actual}")

    verify_tokenizer_reference(args.tokenizer_json)
    tok = Tokenizer.from_file(str(args.tokenizer_json))
    validate_nanochat_tokenizer(tok)
    bos = tok.token_to_id(BOS_TOKEN)
    byte_lengths = token_byte_lengths(args.tokenizer_json)

    excluded = load_excluded_ids(args.exclude_ids)
    dropped: dict[str, list[str]] = {}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.tokenizer_json, args.out_dir / "tokenizer.json")
    start = time.time()
    files, stats = {}, {}
    for split in SPLITS:
        source = args.split_dir / split_meta["split"][split]["file"]
        final = args.out_dir / FILES[split]
        temporary = final.with_suffix(".bin.tmp")
        split_stats = SplitStats(byte_lengths)
        written = 0
        with temporary.open("wb") as out:
            dropped[split] = []
            for texts in batched(iter_jsonl_gz(source, excluded, dropped[split]), args.encode_batch_size):
                pieces = []
                for text, enc in zip(texts, tok.encode_batch(texts, add_special_tokens=False)):
                    ids = enc.ids
                    pieces.append([bos])
                    pieces.append(ids)
                    split_stats.add_text(text, len(ids))
                batch = np.fromiter((t for piece in pieces for t in piece), dtype=np.int64)
                if batch.size and int(batch.max()) >= VOCAB_SIZE:
                    raise ValueError("Token id outside the 32,768-token vocabulary")
                split_stats.add_counts(batch[batch != bos])
                batch.astype(np.uint16).tofile(out)
                written += int(batch.size)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, final)
        if final.stat().st_size != written * 2:
            raise RuntimeError(f"Short write for {final}")
        files[FILES[split]] = {"split": split, "tokens": written, "sha256": sha256_file(final)}
        stats[split] = split_stats.summary()
        print(f"{split}: {split_stats.documents:,} documents, {written:,} tokens "
              f"({stats[split]['tokens_per_byte']:.4f} tokens/byte)", flush=True)

    english = english_reference_stats(tok, args.english_validation, byte_lengths)
    metadata = {
        "format": FORMAT,
        "created_unix": time.time(),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "vocab_size": VOCAB_SIZE,
        "dtype": "uint16",
        "bos_token_id": bos,
        "document_delimiter": BOS_TOKEN,
        "packing": {
            "each_document": "[<|bos|>] + tokens, no truncation",
            "split_documents_across_output_files": False,
            "order": "source order of split_italian.py (streaming shuffle of the pinned source)",
        },
        "tokenizer": {"local_file": "tokenizer.json", "sha256": TOKENIZER_SHA256,
                      "note": "frozen course tokenizer, unchanged"},
        "source_split_metadata": {"sha256": sha256_file(split_meta_path), **split_meta},
        "excluded_documents": {
            "source": str(args.exclude_ids) if args.exclude_ids else None,
            "source_sha256": sha256_file(args.exclude_ids) if args.exclude_ids else None,
            "requested": len(excluded),
            "dropped_per_split": {k: len(v) for k, v in dropped.items()},
            "ids": sorted(i for v in dropped.values() for i in v),
        },
        "files": files,
        "tokenizer_statistics": {"italian": stats, "english_reference": english},
        "seconds": round(time.time() - start, 1),
    }
    (args.out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    it, en = stats["train"], english
    print("\nTokenizer statistics (Italian train vs frozen English validation):")
    for key in ("tokens_per_byte", "tokens_per_char", "tokens_per_word", "single_byte_token_fraction"):
        print(f"  {key:28s} it={it[key]:.4f}  en={en[key]:.4f}  ratio={it[key] / en[key]:.3f}")
    print(f"  median document tokens       it={it['doc_tokens']['p50']:,}  en={en['doc_tokens']['p50']:,}")
    print(f"Metadata: {args.out_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
