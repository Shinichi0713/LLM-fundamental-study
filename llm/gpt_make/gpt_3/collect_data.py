"""
Training data collection / preparation script for GPT-style pretraining.

Features:
- Collect text from Hugging Face datasets (streaming supported)
- Collect text from local files (.txt, .md, .jsonl)
- Basic cleaning and filtering
- Optional simple deduplication by content hash
- Save as JSONL shards
- Optional tokenization into binary .npy/.bin shards (uint16) for fast training

Examples:
  # 1) Download/collect from Hugging Face (streaming)
  python collect_data.py --source hf --dataset wikimedia/wikipedia --subset 20231101.en \
      --split train --text-field text --out-dir data/wiki_en --max-docs 100000

  # 2) Collect from local folder
  python collect_data.py --source local --input-dir ./my_texts --out-dir data/local

  # 3) Tokenize saved JSONL shards with tiktoken (GPT-2 BPE)
  python collect_data.py --tokenize --jsonl-dir data/wiki_en/raw --out-dir data/wiki_en \
      --tokenizer tiktoken --tiktoken-encoding gpt2

Dependencies:
  pip install datasets tqdm
  # optional for tokenization:
  pip install tiktoken numpy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Iterable, Iterator, Optional


def normalize_text(text: str) -> str:
    """Basic text normalization."""
    if not text:
        return ""
    # Normalize line endings and remove excessive whitespace
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_good_text(text: str, min_chars: int, min_lines: int = 1) -> bool:
    if len(text) < min_chars:
        return False
    if min_lines > 1 and text.count("\n") + 1 < min_lines:
        return False
    # Filter extremely repetitive / low-information text heuristically
    # (very simple heuristic: ratio of unique chars)
    unique_ratio = len(set(text)) / max(1, len(text))
    if len(text) > 200 and unique_ratio < 0.05:
        return False
    return True


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def iter_local_files(input_dir: str, exts: tuple[str, ...]) -> Iterator[Path]:
    root = Path(input_dir)
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in exts:
            yield path


def read_text_file(path: Path) -> str:
    # Try common encodings
    for enc in ("utf-8", "utf-8-sig", "cp932", "shift_jis", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def iter_local_texts(input_dir: str) -> Iterator[dict]:
    """Yield documents from local .txt/.md/.jsonl files."""
    for path in iter_local_files(input_dir, exts=(".txt", ".md")):
        text = read_text_file(path)
        yield {"text": text, "source": str(path)}

    for path in iter_local_files(input_dir, exts=(".jsonl",)):
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Common field names
                text = obj.get("text") or obj.get("content") or obj.get("body") or ""
                if text:
                    yield {"text": text, "source": f"{path}:{line_no}", "meta": obj}


def iter_hf_texts(
    dataset_name: str,
    subset: Optional[str],
    split: str,
    text_field: str,
    streaming: bool = True,
    shuffle_buffer: Optional[int] = None,
    seed: int = 42,
) -> Iterator[dict]:
    """Yield documents from a Hugging Face dataset."""
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit(
            "The 'datasets' package is required for --source hf. Install with: pip install datasets"
        ) from e

    ds = load_dataset(dataset_name, subset, split=split, streaming=streaming)

    if shuffle_buffer and streaming:
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    elif (not streaming) and shuffle_buffer:
        ds = ds.shuffle(seed=seed)

    for i, row in enumerate(ds):
        text = row.get(text_field, "")
        if not isinstance(text, str):
            continue
        yield {"text": text, "source": f"hf://{dataset_name}/{subset or 'default'}/{split}/{i}"}


class JsonlShardWriter:
    """Write JSONL records into size-limited shard files."""

    def __init__(self, out_dir: str, prefix: str = "docs", max_records_per_shard: int = 50000):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_records_per_shard = max_records_per_shard
        self.shard_idx = 0
        self.records_in_shard = 0
        self.total_records = 0
        self._fp = None
        self._open_new_shard()

    def _open_new_shard(self) -> None:
        if self._fp is not None:
            self._fp.close()
        shard_path = self.out_dir / f"{self.prefix}_{self.shard_idx:05d}.jsonl"
        self._fp = shard_path.open("w", encoding="utf-8")
        self.shard_idx += 1
        self.records_in_shard = 0
        print(f"[writer] new shard: {shard_path}")

    def write(self, record: dict) -> None:
        assert self._fp is not None
        self._fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records_in_shard += 1
        self.total_records += 1
        if self.records_in_shard >= self.max_records_per_shard:
            self._open_new_shard()

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None


def collect_and_save(args: argparse.Namespace) -> str:
    """Collect raw text documents and save as JSONL shards. Returns raw dir path."""
    raw_dir = os.path.join(args.out_dir, "raw")
    writer = JsonlShardWriter(raw_dir, prefix="docs", max_records_per_shard=args.max_records_per_shard)

    if args.source == "hf":
        source_iter = iter_hf_texts(
            dataset_name=args.dataset,
            subset=args.subset,
            split=args.split,
            text_field=args.text_field,
            streaming=not args.no_streaming,
            shuffle_buffer=args.shuffle_buffer,
            seed=args.seed,
        )
    elif args.source == "local":
        if not args.input_dir:
            raise SystemExit("--input-dir is required for --source local")
        source_iter = iter_local_texts(args.input_dir)
    else:
        raise SystemExit(f"Unknown source: {args.source}")

    seen_hashes: set[str] = set()
    seen_count = 0
    kept_count = 0

    try:
        for doc in source_iter:
            seen_count += 1
            text = normalize_text(doc.get("text", ""))
            if not is_good_text(text, min_chars=args.min_chars, min_lines=args.min_lines):
                continue

            if args.dedup:
                h = content_hash(text)
                if h in seen_hashes:
                    continue
                # Bound memory for dedup set
                if len(seen_hashes) < args.dedup_max_size:
                    seen_hashes.add(h)

            record = {
                "text": text,
                "source": doc.get("source", "unknown"),
            }
            writer.write(record)
            kept_count += 1

            if kept_count % args.log_interval == 0:
                print(f"[collect] seen={seen_count} kept={kept_count}")

            if args.max_docs and kept_count >= args.max_docs:
                print(f"[collect] reached max_docs={args.max_docs}")
                break
    finally:
        writer.close()

    stats = {
        "seen": seen_count,
        "kept": kept_count,
        "dedup_enabled": args.dedup,
        "source": args.source,
        "dataset": args.dataset,
        "subset": args.subset,
        "split": args.split,
    }
    stats_path = Path(args.out_dir) / "collect_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[collect] done. stats: {stats}")
    print(f"[collect] stats saved to: {stats_path}")
    return raw_dir


# ====================================================================
# Tokenization (optional): JSONL -> binary token shards
# ====================================================================
def iter_jsonl_texts(jsonl_dir: str) -> Iterator[str]:
    for path in sorted(Path(jsonl_dir).glob("*.jsonl")):
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = obj.get("text")
                if isinstance(text, str) and text:
                    yield text


def build_tokenizer(args: argparse.Namespace):
    """Return an encode(text)->list[int] function and vocab size (or None)."""
    if args.tokenizer == "tiktoken":
        try:
            import tiktoken
        except ImportError as e:
            raise SystemExit("tiktoken is required. Install with: pip install tiktoken") from e
        enc = tiktoken.get_encoding(args.tiktoken_encoding)

        def encode(text: str) -> list[int]:
            return enc.encode_ordinary(text)

        return encode, enc.n_vocab

    if args.tokenizer == "hf":
        try:
            from transformers import AutoTokenizer
        except ImportError as e:
            raise SystemExit("transformers is required for --tokenizer hf. Install with: pip install transformers") from e
        tok = AutoTokenizer.from_pretrained(args.hf_tokenizer_name, use_fast=True)

        def encode(text: str) -> list[int]:
            return tok.encode(text, add_special_tokens=False)

        vocab_size = getattr(tok, "vocab_size", None)
        return encode, vocab_size

    raise SystemExit(f"Unknown tokenizer: {args.tokenizer}")


def tokenize_jsonl_to_bins(args: argparse.Namespace) -> None:
    """Tokenize JSONL shards into uint16 .bin files (memmap-friendly)."""
    try:
        import numpy as np
    except ImportError as e:
        raise SystemExit("numpy is required for tokenization. Install with: pip install numpy") from e

    encode, vocab_size = build_tokenizer(args)
    if vocab_size is not None and vocab_size > 65535:
        dtype = np.uint32
        print(f"[tokenize] vocab_size={vocab_size} > 65535, using uint32")
    else:
        dtype = np.uint16
        print(f"[tokenize] using uint16 (vocab_size={vocab_size})")

    jsonl_dir = args.jsonl_dir
    if not jsonl_dir:
        jsonl_dir = os.path.join(args.out_dir, "raw")
    if not os.path.isdir(jsonl_dir):
        raise SystemExit(f"JSONL directory not found: {jsonl_dir}")

    out_dir = Path(args.out_dir) / "tokenized"
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_tokens: list[int] = []
    shard_idx = 0
    total_tokens = 0
    total_docs = 0

    def flush_shard() -> None:
        nonlocal shard_tokens, shard_idx, total_tokens
        if not shard_tokens:
            return
        arr = np.array(shard_tokens, dtype=dtype)
        out_path = out_dir / f"tokens_{shard_idx:05d}.bin"
        arr.tofile(out_path)
        total_tokens += len(shard_tokens)
        print(f"[tokenize] wrote {out_path} ({len(shard_tokens):,} tokens)")
        shard_tokens = []
        shard_idx += 1

    eos_token_id = args.eos_token_id
    for text in iter_jsonl_texts(jsonl_dir):
        ids = encode(text)
        if eos_token_id is not None:
            ids = ids + [eos_token_id]
        if not ids:
            continue
        shard_tokens.extend(ids)
        total_docs += 1

        if len(shard_tokens) >= args.tokens_per_shard:
            flush_shard()

        if total_docs % args.log_interval == 0:
            print(f"[tokenize] docs={total_docs:,} buffered_tokens={len(shard_tokens):,} total_written={total_tokens:,}")

        if args.max_tokens and (total_tokens + len(shard_tokens)) >= args.max_tokens:
            # Trim to max_tokens
            remaining = args.max_tokens - total_tokens
            if remaining > 0:
                shard_tokens = shard_tokens[:remaining]
                flush_shard()
            print(f"[tokenize] reached max_tokens={args.max_tokens}")
            break

    flush_shard()

    meta = {
        "tokenizer": args.tokenizer,
        "tiktoken_encoding": args.tiktoken_encoding,
        "hf_tokenizer_name": args.hf_tokenizer_name,
        "vocab_size": vocab_size,
        "dtype": str(dtype),
        "total_tokens": total_tokens,
        "total_docs": total_docs,
        "tokens_per_shard": args.tokens_per_shard,
        "eos_token_id": eos_token_id,
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[tokenize] done. total_tokens={total_tokens:,} total_docs={total_docs:,}")
    print(f"[tokenize] meta saved to: {meta_path}")


# ====================================================================
# CLI
# ====================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Collect and prepare training data for GPT pretraining.")
    p.add_argument("--source", choices=["hf", "local"], default="hf", help="Data source type")
    p.add_argument("--out-dir", type=str, default="data", help="Output directory")

    # HF source options
    p.add_argument("--dataset", type=str, default="wikimedia/wikipedia", help="Hugging Face dataset name")
    p.add_argument("--subset", type=str, default="20231101.en", help="Hugging Face dataset subset/config")
    p.add_argument("--split", type=str, default="train", help="Dataset split")
    p.add_argument("--text-field", type=str, default="text", help="Text field name in dataset")
    p.add_argument("--no-streaming", action="store_true", help="Disable streaming mode for HF datasets")
    p.add_argument("--shuffle-buffer", type=int, default=10000, help="Shuffle buffer size (streaming)")

    # Local source options
    p.add_argument("--input-dir", type=str, default=None, help="Local input directory for --source local")

    # Filtering / cleaning
    p.add_argument("--min-chars", type=int, default=200, help="Minimum character length to keep a document")
    p.add_argument("--min-lines", type=int, default=1, help="Minimum number of lines to keep a document")
    p.add_argument("--dedup", action="store_true", help="Enable simple hash deduplication")
    p.add_argument("--dedup-max-size", type=int, default=2_000_000, help="Max hashes to keep in memory")
    p.add_argument("--max-docs", type=int, default=100000, help="Max documents to keep (0 = no limit)")

    # Output
    p.add_argument("--max-records-per-shard", type=int, default=50000, help="JSONL records per shard")
    p.add_argument("--log-interval", type=int, default=1000, help="Progress log interval")
    p.add_argument("--seed", type=int, default=42, help="Random seed")

    # Tokenization options
    p.add_argument("--tokenize", action="store_true", help="Tokenize JSONL shards after collection")
    p.add_argument("--tokenize-only", action="store_true", help="Only run tokenization on existing JSONL")
    p.add_argument("--jsonl-dir", type=str, default=None, help="JSONL directory for tokenization")
    p.add_argument("--tokenizer", choices=["tiktoken", "hf"], default="tiktoken", help="Tokenizer backend")
    p.add_argument("--tiktoken-encoding", type=str, default="gpt2", help="tiktoken encoding name")
    p.add_argument("--hf-tokenizer-name", type=str, default="gpt2", help="Hugging Face tokenizer name")
    p.add_argument("--tokens-per-shard", type=int, default=2_000_000, help="Tokens per binary shard")
    p.add_argument("--max-tokens", type=int, default=0, help="Max tokens to write (0 = no limit)")
    p.add_argument("--eos-token-id", type=int, default=None, help="Optional EOS token id to append per doc")

    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    random.seed(args.seed)

    # Normalize "0 means no limit"
    if args.max_docs == 0:
        args.max_docs = None
    if args.max_tokens == 0:
        args.max_tokens = None

    if args.tokenize_only:
        tokenize_jsonl_to_bins(args)
        return

    raw_dir = collect_and_save(args)
    print(f"[main] raw JSONL saved under: {raw_dir}")

    if args.tokenize:
        if args.jsonl_dir is None:
            args.jsonl_dir = raw_dir
        tokenize_jsonl_to_bins(args)


if __name__ == "__main__":
    main()
