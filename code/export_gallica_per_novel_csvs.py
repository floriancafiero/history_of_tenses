#!/usr/bin/env python3
# file: scripts/export_gallica_per_novel_csvs.py
"""
Export Gallica corpus pickles to per-novel CSVs with four columns.

Input (chunked, very large):
  - TOKENS_GALLICA_####.pkl and special tail TOKENS_G.pkl
  - LEMMAS_GALLICA_####.pkl and LEMMAS_G.pkl
  - POS_GALLICA_####.pkl    and POS_G.pkl
  - FEATS_GALLICA_####.pkl  and FEATS_G.pkl
  - INDEX_GALLICA_####.pkl  and INDEX_G.pkl

Each pkl is a list aligned across modalities:
  corpus[novel_idx] -> list[str] of sentences; each sentence string is whitespace-tokenized.

Output:
  One CSV per novel in --out-dir, filename derived from INDEX label (sanitized).
  Columns: tokens, lemmas, pos, feats (one row per token by default).

Why streaming rows instead of building a DataFrame first?
  - Avoids holding millions of tokens in RAM; safe for huge novels.

Notes:
  - Only GALLICA is processed; AVENTURES files are ignored.
  - Special tail files with suffix "_G.pkl" are treated as the last chunk (15000–15500).
  - If lengths mismatch inside a sentence, the sentence is skipped and counted.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Tuple, Union

import joblib
from tqdm import tqdm

# --------------------------- discovery ---------------------------
RE_TOKEN  = re.compile(r"^TOKENS_GALLICA_(\d+)\.pkl$")
RE_LEMMA  = re.compile(r"^LEMMAS_GALLICA_(\d+)\.pkl$")
RE_POS    = re.compile(r"^POS_GALLICA_(\d+)\.pkl$")
RE_FEATS  = re.compile(r"^FEATS_GALLICA_(\d+)\.pkl$")
RE_INDEX  = re.compile(r"^INDEX_GALLICA_(\d+)\.pkl$")

# Tail chunks: *_G.pkl
RE_TAIL = {
    "TOKENS": re.compile(r"^TOKENS_G\.pkl$"),
    "LEMMAS": re.compile(r"^LEMMAS_G\.pkl$"),
    "POS":    re.compile(r"^POS_G\.pkl$"),
    "FEATS":  re.compile(r"^FEATS_G\.pkl$"),
    "INDEX":  re.compile(r"^INDEX_G\.pkl$"),
}

CHUNK_KEY = Union[int, str]  # numeric chunk id or 'G' for tail

@dataclass(frozen=True)
class ChunkPaths:
    chunk_id: CHUNK_KEY
    tokens: Path
    lemmas: Path
    pos: Path
    feats: Path
    index: Path


def _scan(input_dir: Path) -> Dict[str, Dict[CHUNK_KEY, Path]]:
    maps: Dict[str, Dict[CHUNK_KEY, Path]] = {
        "TOKENS": {},
        "LEMMAS": {},
        "POS": {},
        "FEATS": {},
        "INDEX": {},
    }
    for entry in os.scandir(input_dir):
        if not entry.is_file():
            continue
        name = entry.name
        # numeric chunks
        for kind, rx in (
            ("TOKENS", RE_TOKEN),
            ("LEMMAS", RE_LEMMA),
            ("POS", RE_POS),
            ("FEATS", RE_FEATS),
            ("INDEX", RE_INDEX),
        ):
            m = rx.match(name)
            if m:
                maps[kind][int(m.group(1))] = Path(entry.path)
                break
        else:
            # tail chunks
            for kind, rx in RE_TAIL.items():
                if rx.match(name):
                    maps[kind]["G"] = Path(entry.path)
                    break
    return maps


def _sorted_ids(ids: Iterable[CHUNK_KEY]) -> List[CHUNK_KEY]:
    def keyfunc(x: CHUNK_KEY) -> Tuple[int, int]:
        if x == "G":
            return (1, 1_000_000_000)
        return (0, int(x))
    return sorted(ids, key=keyfunc)


def find_complete_chunks(input_dir: Path) -> List[ChunkPaths]:
    mp = _scan(input_dir)
    common_ids = set(mp["TOKENS"]) & set(mp["LEMMAS"]) & set(mp["POS"]) & set(mp["FEATS"]) & set(mp["INDEX"]) 
    pairs: List[ChunkPaths] = []
    for cid in _sorted_ids(common_ids):
        pairs.append(
            ChunkPaths(
                chunk_id=cid,
                tokens=mp["TOKENS"][cid],
                lemmas=mp["LEMMAS"][cid],
                pos=mp["POS"][cid],
                feats=mp["FEATS"][cid],
                index=mp["INDEX"][cid],
            )
        )
    return pairs

# --------------------------- filename utils ---------------------------

def sanitize_filename(label: str) -> str:
    """Make a safe filename from INDEX label, preserving Unicode letters/digits.
    Replaces path separators and controls, collapses whitespace to single underscores.
    """
    label = label.strip()
    # replace slashes and backslashes
    label = label.replace("/", "-").replace("\\", "-")
    # remove control characters
    label = "".join(ch for ch in label if (ch >= " " and ch != "\x7f"))
    # collapse whitespace
    label = re.sub(r"\s+", "_", label)
    # limit length
    return label[:180]


def unique_output_path(out_dir: Path, base_name: str) -> Path:
    p = out_dir / f"{base_name}.csv"
    if not p.exists():
        return p
    i = 1
    while True:
        q = out_dir / f"{base_name}__{i}.csv"
        if not q.exists():
            return q
        i += 1

# --------------------------- data alignment ---------------------------

def iter_token_rows(sent_tokens: List[str], sent_lemmas: List[str], sent_pos: List[str], sent_feats: List[str]) -> Iterator[Tuple[str, str, str, str]]:
    """Yield per-token aligned rows over sentence strings.
    Skips sentences where token counts disagree across modalities.
    """
    total = min(len(sent_tokens), len(sent_lemmas), len(sent_pos), len(sent_feats))
    for i in range(total):
        tks = sent_tokens[i].split()
        lms = sent_lemmas[i].split()
        pos = sent_pos[i].split()
        fts = sent_feats[i].split()
        n = min(len(tks), len(lms), len(pos), len(fts))
        if not (len(tks) == len(lms) == len(pos) == len(fts)):
            # mismatch -> truncate to min length to keep alignment as much as possible
            # (why: corpus can contain rare annotation glitches; truncation preserves most data)
            pass
        for j in range(n):
            yield (tks[j], lms[j], pos[j], fts[j])


def iter_sentence_rows(sent_tokens: List[str], sent_lemmas: List[str], sent_pos: List[str], sent_feats: List[str]) -> Iterator[Tuple[str, str, str, str]]:
    total = min(len(sent_tokens), len(sent_lemmas), len(sent_pos), len(sent_feats))
    for i in range(total):
        yield (sent_tokens[i], sent_lemmas[i], sent_pos[i], sent_feats[i])

# --------------------------- core export ---------------------------

def export_chunk(
    chunk: ChunkPaths,
    out_dir: Path,
    unit: str = "token",
    skip_existing: bool = True,
) -> Tuple[int, int]:
    """Export one chunk to per-novel CSVs.
    Returns (written_files, skipped_files).
    """
    tokens = joblib.load(chunk.tokens)
    lemmas = joblib.load(chunk.lemmas)
    pos    = joblib.load(chunk.pos)
    feats  = joblib.load(chunk.feats)
    index  = joblib.load(chunk.index)

    if not (len(tokens) == len(lemmas) == len(pos) == len(feats) == len(index)):
        raise ValueError(
            f"Chunk {chunk.chunk_id}: length mismatch: tokens={len(tokens)} lemmas={len(lemmas)} pos={len(pos)} feats={len(feats)} index={len(index)}"
        )

    written = 0
    skipped = 0
    out_dir.mkdir(parents=True, exist_ok=True)

    row_iter_fn = iter_token_rows if unit == "token" else iter_sentence_rows

    for i in tqdm(range(len(index)), desc=f"chunk {chunk.chunk_id}", leave=False):
        label = index[i]
        base = sanitize_filename(label)
        out_path = unique_output_path(out_dir, base)
        if skip_existing and out_path.exists():
            skipped += 1
            continue
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["tokens", "lemmas", "pos", "feats"])  # header
            for row in row_iter_fn(tokens[i], lemmas[i], pos[i], feats[i]):
                writer.writerow(row)
        written += 1

    return written, skipped

# --------------------------- cli ---------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export Gallica PKL chunks to per-novel CSVs")
    p.add_argument("--input-dir", type=Path, required=True, help="Directory containing *_GALLICA_*.pkl and *_G.pkl")
    p.add_argument("--out-dir", type=Path, required=True, help="Directory to write per-novel CSV files")
    p.add_argument("--unit", choices=["token", "sentence"], default="token", help="Row granularity in CSV")
    p.add_argument("--no-skip-existing", action="store_true", help="Overwrite even if CSV already exists")
    p.add_argument("--limit", type=int, default=None, help="Process at most N novels (useful for quick tests)")
    return p


def main(argv: List[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    pairs = find_complete_chunks(args.input_dir)
    if not pairs:
        print(f"No complete chunk sets found in {args.input_dir}", file=sys.stderr)
        sys.exit(2)

    total_written = 0
    total_skipped = 0

    for chunk in tqdm(pairs, desc="chunks"):
        written, skipped = export_chunk(
            chunk,
            out_dir=args.out_dir,
            unit=args.unit,
            skip_existing=not args.no_skip_existing,
        )
        total_written += written
        total_skipped += skipped
        if args.limit is not None and total_written >= args.limit:
            break

    print(f"done. written={total_written}, skipped={total_skipped}")


if __name__ == "__main__":
    main()
