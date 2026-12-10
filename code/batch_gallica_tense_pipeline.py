#!/usr/bin/env python3
# file: scripts/batch_gallica_tense_pipeline.py
"""
Batch processor for FEATS/INDEX Gallica PKLs (very large files).

• Discovers FEATS_GALLICA_*.pkl and INDEX_GALLICA_*.pkl pairs.
• Processes each pair chunk-by-chunk to keep memory bounded.
• Counts French verb tenses per chapter, normalizes to % per chapter.
• Writes an append-only per-chapter CSV and a per-year averaged CSV.
• Resumable via JSON checkpoint.

Assumptions
- Each FEATS file contains: list[chapter] where chapter is iterable[str], each str encodes token features separated by whitespace, and each token has pipe-separated morph features (e.g., "...|Tense=Pres|VerbForm=Fin|...").
- Each INDEX file contains: list[str] of chapter identifiers; len(index) == len(feats).
- Year is the integer prefix before first '_' in index label.

Why some choices
- Chunk-by-chunk loading + CSV appends prevents exhausting RAM.
- Checkpoint avoids recomputation after interruption.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

# --------------------------- Discovery utils ---------------------------

CHUNK_RE = re.compile(r"^(?P<prefix>FEATS_GALLICA)_(?P<id>\d+)\.pkl$")
INDEX_RE = re.compile(r"^(?P<prefix>INDEX_GALLICA)_(?P<id>\d+)\.pkl$")

TENSE_COLS = [
    "Présent",
    "Imparfait",
    "Passé simple",
    "Passé composé",
    "Futur",
    "Plus que parfait",
]

@dataclass(frozen=True)
class ChunkPair:
    chunk_id: int
    feats_path: Path
    index_path: Path


def find_chunk_pairs(input_dir: Path) -> List[ChunkPair]:
    feats: Dict[int, Path] = {}
    index: Dict[int, Path] = {}
    for entry in os.scandir(input_dir):
        if not entry.is_file():
            continue
        name = entry.name
        m = CHUNK_RE.match(name)
        if m:
            feats[int(m.group("id"))] = Path(entry.path)
            continue
        m = INDEX_RE.match(name)
        if m:
            index[int(m.group("id"))] = Path(entry.path)
            continue
    ids = sorted(set(feats) & set(index))
    pairs = [ChunkPair(i, feats[i], index[i]) for i in ids]
    return pairs


# --------------------------- Core counting ---------------------------

def count_verb_tenses(chapter_feats: Iterable[str]) -> Dict[str, int]:
    """Count verb tenses for one chapter.

    Minimal state; string membership checks keep CPU/cache friendly.
    """
    counts = {
        "Présent": 0,
        "Imparfait": 0,
        "Passé simple": 0,
        "Passé composé": 0,
        "Futur": 0,
        "Plus que parfait": 0,
    }

    for sent in chapter_feats:
        tokens = sent.split()
        n = len(tokens)
        for i, tok in enumerate(tokens):
            cur = tok.split("|")
            nxt = tokens[i + 1].split("|") if i + 1 < n else []

            cur_has = set(cur)
            nxt_has = set(nxt)

            if "VerbForm=Fin" in cur_has:
                if "Tense=Pres" in cur_has:
                    # Passé composé: finite aux (present) + next past participle
                    if "VerbForm=Part" in nxt_has and "Tense=Past" in nxt_has:
                        counts["Passé composé"] += 1
                    else:
                        counts["Présent"] += 1
                elif "Tense=Imp" in cur_has:
                    # Plus-que-parfait: finite aux (imparfait) + next past participle
                    if "VerbForm=Part" in nxt_has and "Tense=Past" in nxt_has:
                        counts["Plus que parfait"] += 1
                    else:
                        counts["Imparfait"] += 1
                elif "Tense=Fut" in cur_has:
                    counts["Futur"] += 1
                elif "Tense=Past" in cur_has:
                    counts["Passé simple"] += 1
    return counts


def moulinette(list_book_feats: Iterable[Iterable[str]]) -> List[Dict[str, int]]:
    return [count_verb_tenses(chapter_feats) for chapter_feats in tqdm(list_book_feats, leave=False)]


# --------------------------- Processing one chunk ---------------------------

def extract_year(col_name: str) -> int:
    # Expect prefix like "\d+_..."; return -1 if not parseable
    prefix = col_name.split("_", 1)[0]
    try:
        return int(prefix)
    except ValueError:
        return -1


def chunk_to_dataframe(chunk_counts: List[Dict[str, int]], index_labels: List[str]) -> pd.DataFrame:
    if len(chunk_counts) != len(index_labels):
        raise ValueError(
            f"Mismatched lengths: counts={len(chunk_counts)} vs index={len(index_labels)}"
        )
    df = pd.DataFrame(chunk_counts)
    df.insert(0, "col_name", index_labels)
    df["date"] = df["col_name"].map(extract_year).astype(int)
    return df


def normalize_rows(df: pd.DataFrame, tense_cols: List[str]) -> pd.DataFrame:
    df = df.copy()
    totals = df[tense_cols].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        df[tense_cols] = (df[tense_cols].div(totals.replace(0, np.nan), axis=0) * 100).fillna(0)
    return df


# --------------------------- Checkpointing ---------------------------

def load_checkpoint(path: Path) -> Dict[str, List[int]]:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {"done": []}


def save_checkpoint(path: Path, state: Dict[str, List[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


# --------------------------- Main batch pipeline ---------------------------

def process_all(
    input_dir: Path,
    out_per_chapter: Path,
    out_per_year: Path,
    checkpoint_path: Path,
    dry_run: bool = False,
    make_plot: bool = False,
) -> None:
    pairs = find_chunk_pairs(input_dir)
    if not pairs:
        raise SystemExit(f"No FEATS/INDEX pairs found in {input_dir}")

    state = load_checkpoint(checkpoint_path)
    done_ids = set(state.get("done", []))

    # Prepare CSV header if starting fresh
    header_needed = not out_per_chapter.exists()

    for pair in tqdm(pairs, desc="Chunks"):
        if pair.chunk_id in done_ids:
            continue
        if dry_run:
            print(f"[DRY] would process chunk {pair.chunk_id}: {pair.feats_path.name}")
            continue

        # Load
        feats = joblib.load(pair.feats_path)
        idx = joblib.load(pair.index_path)

        # Compute
        counts = moulinette(feats)
        df_chunk = chunk_to_dataframe(counts, idx)
        df_norm = normalize_rows(df_chunk, TENSE_COLS)

        # Append CSV
        out_per_chapter.parent.mkdir(parents=True, exist_ok=True)
        df_norm.to_csv(out_per_chapter, mode="a", header=header_needed, index=False)
        header_needed = False

        # Cleanup
        del feats, idx, counts, df_chunk, df_norm
        gc.collect()

        # Mark checkpoint
        done_ids.add(pair.chunk_id)
        state["done"] = sorted(done_ids)
        save_checkpoint(checkpoint_path, state)

    if dry_run:
        return

    # Aggregate per-year averages
    df_all = pd.read_csv(out_per_chapter)
    melted = df_all.melt(
        id_vars=["col_name", "date"], value_vars=TENSE_COLS, var_name="Tense", value_name="Normalized Frequency"
    )
    per_year = (
        melted.groupby(["date", "Tense"], as_index=False)["Normalized Frequency"].mean().sort_values(["date", "Tense"])
    )
    out_per_year.parent.mkdir(parents=True, exist_ok=True)
    per_year.to_csv(out_per_year, index=False)

    if make_plot:
        # Optional simple matplotlib plot (no styling for portability)
        import matplotlib.pyplot as plt  # local import to avoid forcing dependency at import time

        plt.figure(figsize=(12, 6))
        for tense in TENSE_COLS:
            subset = per_year[per_year["Tense"] == tense]
            plt.plot(subset["date"], subset["Normalized Frequency"], label=tense)
        plt.xlabel("Year")
        plt.ylabel("Normalized frequency (mean % per year)")
        plt.legend()
        plot_path = out_per_year.with_suffix(".png")
        plt.savefig(plot_path, bbox_inches="tight", dpi=200)
        plt.close()


# --------------------------- CLI ---------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Batch tense counting over Gallica PKL chunks")
    p.add_argument("--input-dir", type=Path, required=True, help="Directory containing FEATS/INDEX PKLs")
    p.add_argument(
        "--out-per-chapter",
        type=Path,
        default=Path("data/DF_EVOL_TENSE_GALLICA_per_chapter.csv"),
        help="Append-only per-chapter normalized CSV",
    )
    p.add_argument(
        "--out-per-year",
        type=Path,
        default=Path("data/DF_EVOL_TENSE_GALLICA_by_year.csv"),
        help="Per-year averaged CSV",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/DF_EVOL_TENSE_GALLICA.checkpoint.json"),
        help="Checkpoint file for processed chunk ids",
    )
    p.add_argument("--dry-run", action="store_true", help="List planned chunks without processing")
    p.add_argument("--plot", action="store_true", help="Also emit a simple PNG per-year plot")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    process_all(
        input_dir=args.input_dir,
        out_per_chapter=args.out_per_chapter,
        out_per_year=args.out_per_year,
        checkpoint_path=args.checkpoint,
        dry_run=args.dry_run,
        make_plot=args.plot,
    )


if __name__ == "__main__":
    main()
