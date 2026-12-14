"""Make a copy of a prepared Italian corpus whose training documents are in a different order.

Used for the Track F data-order replicate: the adaptation runs read it_train.bin sequentially
and have no other randomness (fixed base weights, no dropout, no wrap), so the seed alone does
not change a run. This script permutes whole documents (each starts with <|bos|>) of
it_train.bin with a fixed seed. Dev, test and the tokenizer are copied byte-identical. The
documents and token counts are unchanged; only their order (and so which documents fall inside
a given token budget) differs. The output is a new directory with its own metadata recording
the source, seed and operation.

    python scripts/permute_italian_train.py --source-dir data/italian_v1 \
        --out-dir data/italian_v1_order1338 --seed 1338
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from italian_data import FILES, VOCAB_SIZE, load_italian_metadata  # noqa: E402
from validation_reference import sha256_file  # noqa: E402

CHUNK_TOKENS = 64 * 1024 * 1024


def document_bounds(tokens: np.ndarray, bos: int) -> tuple[np.ndarray, np.ndarray]:
    starts = np.flatnonzero(tokens == bos)
    if starts.size == 0 or starts[0] != 0:
        raise ValueError("Training stream must start with <|bos|> and contain BOS-delimited documents")
    ends = np.append(starts[1:], len(tokens))
    return starts, ends


def token_counts(tokens: np.ndarray) -> np.ndarray:
    """Token-id histogram in bounded-memory chunks (the full stream as int64 would need ~9 GB)."""
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    for begin in range(0, len(tokens), CHUNK_TOKENS):
        counts += np.bincount(tokens[begin:begin + CHUNK_TOKENS], minlength=VOCAB_SIZE)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"{args.out_dir} is not empty; choose a fresh directory")
    start_time = time.time()
    meta = load_italian_metadata(args.source_dir, verify_hashes=tuple(FILES))
    bos = int(meta["bos_token_id"])
    source = args.source_dir / FILES["train"]
    tokens = np.memmap(source, dtype=np.uint16, mode="r")
    starts, ends = document_bounds(tokens, bos)
    order = np.random.default_rng(args.seed).permutation(len(starts))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", FILES["dev"], FILES["test"]):
        shutil.copy2(args.source_dir / name, args.out_dir / name)
    final = args.out_dir / FILES["train"]
    temporary = final.with_suffix(".bin.tmp")
    written = 0
    with temporary.open("wb") as out:
        pieces, size = [], 0
        for doc in order:
            pieces.append(tokens[starts[doc]:ends[doc]])
            size += int(ends[doc] - starts[doc])
            if size >= CHUNK_TOKENS:
                np.concatenate(pieces).tofile(out)
                written += size
                pieces, size = [], 0
        if pieces:
            np.concatenate(pieces).tofile(out)
            written += size
        out.flush()
        os.fsync(out.fileno())
    os.replace(temporary, final)

    # Same documents, same tokens, different order.
    permuted = np.memmap(final, dtype=np.uint16, mode="r")
    if written != len(tokens) or len(permuted) != len(tokens):
        raise RuntimeError("Token count changed during permutation")
    new_starts, new_ends = document_bounds(permuted, bos)
    if not np.array_equal(np.sort(new_ends - new_starts), np.sort(ends - starts)):
        raise RuntimeError("Document lengths changed during permutation")
    if not np.array_equal(token_counts(permuted), token_counts(tokens)):
        raise RuntimeError("Token multiset changed during permutation")
    for split in ("dev", "test"):
        if sha256_file(args.out_dir / FILES[split]) != meta["files"][FILES[split]]["sha256"]:
            raise RuntimeError(f"{split} copy is not byte-identical")

    new_meta = copy.deepcopy(meta)
    new_meta["files"][FILES["train"]]["sha256"] = sha256_file(final)
    new_meta["packing"]["order"] = (f"training documents of {args.source_dir} permuted with seed {args.seed}; "
                                    "dev/test unchanged")
    new_meta["derived_from"] = {
        "source_dir": str(args.source_dir),
        "source_metadata_sha256": sha256_file(args.source_dir / "metadata.json"),
        "source_train_sha256": meta["files"][FILES["train"]]["sha256"],
        "operation": "permutation of whole BOS-delimited documents of it_train.bin; dev, test, tokenizer copied",
        "seed": args.seed,
        "rng": "numpy.random.default_rng(seed).permutation(documents)",
        "documents": int(len(starts)),
        "first_source_documents_in_new_order": order[:10].tolist(),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "seconds": round(time.time() - start_time, 1),
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(new_meta, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
    load_italian_metadata(args.out_dir, verify_hashes=tuple(FILES))
    print(f"{len(starts):,} documents, {written:,} tokens permuted with seed {args.seed} -> {args.out_dir}")


if __name__ == "__main__":
    main()
