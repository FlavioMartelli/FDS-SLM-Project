"""Shared helpers for the Italian corpus (tokenized by prepare_italian.py).

The Italian corpus keeps the frozen tokenizer and the packed uint16 format
used by the pretraining loader: every document starts with <|bos|> and no document
crosses a split file. Bits-per-byte uses an exact per-token UTF-8 byte table.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from validation_reference import TOKENIZER_SHA256, sha256_file, verify_tokenizer_reference

FORMAT = "miniple-italian-v1"
VOCAB_SIZE = 32_768
SPLITS = ("train", "dev", "test")
FILES = {split: f"it_{split}.bin" for split in SPLITS}


def _unicode_to_byte() -> dict[str, int]:
    """Inverse of the GPT-2 byte-level alphabet used by the course tokenizer."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_byte_lengths(tokenizer_path: Path) -> np.ndarray:
    """UTF-8 byte length of every token id; special tokens (e.g. BOS) have length 0."""
    spec = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))
    vocab = spec["model"]["vocab"]
    special = {int(t["id"]) for t in spec.get("added_tokens", [])}
    table = _unicode_to_byte()
    lengths = np.zeros(VOCAB_SIZE, dtype=np.int64)
    for piece, index in vocab.items():
        if int(index) in special:
            continue
        lengths[int(index)] = len(bytes(table[ch] for ch in piece))
    return lengths


def metadata_fingerprint(meta: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def load_italian_metadata(data_dir: Path, verify_hashes: tuple[str, ...] = ()) -> dict[str, Any]:
    """Validate format, frozen tokenizer and file sizes; hash the named splits."""
    data_dir = Path(data_dir)
    path = data_dir / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run prepare_italian.py first.")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} corpus")
    if int(meta.get("vocab_size", -1)) != VOCAB_SIZE:
        raise ValueError("Italian corpus must use the frozen 32,768-token tokenizer")
    if meta.get("tokenizer", {}).get("sha256") != TOKENIZER_SHA256:
        raise ValueError("Italian corpus metadata does not declare the frozen tokenizer")
    verify_tokenizer_reference(data_dir / "tokenizer.json")
    for split, name in FILES.items():
        record = meta["files"][name]
        file = data_dir / name
        if not file.exists():
            raise FileNotFoundError(f"Missing Italian token file: {file}")
        if file.stat().st_size != int(record["tokens"]) * 2:
            raise ValueError(f"Token count mismatch for {file}: metadata={record['tokens']:,}")
        if split in verify_hashes and sha256_file(file) != record["sha256"]:
            raise ValueError(f"SHA256 mismatch for {file}; the corpus was modified after preparation")
    return meta


def target_bytes(tokens_path: Path, sequences: int, seq_len: int, byte_lengths: np.ndarray) -> int:
    """UTF-8 bytes covered by the first sequences*seq_len next-token targets of a stream."""
    need = sequences * seq_len + 1
    tokens = np.memmap(tokens_path, dtype=np.uint16, mode="r")
    if len(tokens) < need:
        raise ValueError(f"{tokens_path} has {len(tokens):,} tokens; evaluation needs {need:,}")
    return int(byte_lengths[np.asarray(tokens[1:need], dtype=np.int64)].sum())
