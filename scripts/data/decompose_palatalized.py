#!/usr/bin/env python3
"""Decompose palatalized/labialized compound tokens in TSV files.

Transforms compound tokens like 'ky' -> 'k y', 'gw' -> 'g w' in both
phones and prosody_or_stress columns. This eliminates the mismatch between
the model vocabulary (which uses compound tokens) and WikiPron evaluation
data (which uses decomposed forms).

Usage:
    python scripts/data/decompose_palatalized.py \
        --input data/train/ja_train_300k.tsv \
        --output data/train/ja_train_300k_decomposed.tsv

    # Process multiple files at once
    python scripts/data/decompose_palatalized.py \
        --input data/train/ja_train_300k.tsv data/eval/ja_sentence_dev.tsv \
        --output data/train/ja_train_300k_decomposed.tsv data/eval/ja_sentence_dev_decomposed.tsv
"""
import argparse
import csv
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from normalize_ipa import PALATALIZED_DECOMPOSE, LABIALIZED_DECOMPOSE  # noqa: E402

# Merge both decomposition dicts
ALL_DECOMPOSE = {**PALATALIZED_DECOMPOSE, **LABIALIZED_DECOMPOSE}


def decompose_tokens(token_str: str) -> str:
    """Decompose compound tokens in a space-separated token string.

    Args:
        token_str: Space-separated tokens, e.g. "^ ky o [ o k a i d o o $"

    Returns:
        String with compound tokens replaced by decomposed forms.
    """
    if not token_str or not token_str.strip():
        return token_str

    tokens = token_str.split()
    result = []
    for tok in tokens:
        if tok in ALL_DECOMPOSE:
            result.extend(ALL_DECOMPOSE[tok])
        else:
            result.append(tok)
    return " ".join(result)


def process_tsv(input_path: str, output_path: str) -> dict:
    """Process a single TSV file, decomposing compound tokens.

    Returns:
        Stats dict with counts of decomposed tokens.
    """
    stats = {"rows": 0, "phones_decomposed": 0, "prosody_decomposed": 0}

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin, delimiter="\t")
        fieldnames = reader.fieldnames
        if not fieldnames:
            print(f"  Warning: empty file {input_path}")
            return stats

        writer = csv.DictWriter(fout, fieldnames=fieldnames, delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()

        for row in reader:
            stats["rows"] += 1

            # Decompose phones column
            orig_phones = row.get("phones", "")
            new_phones = decompose_tokens(orig_phones)
            if new_phones != orig_phones:
                stats["phones_decomposed"] += 1
            row["phones"] = new_phones

            # Decompose prosody_or_stress column
            orig_prosody = row.get("prosody_or_stress", "")
            new_prosody = decompose_tokens(orig_prosody)
            if new_prosody != orig_prosody:
                stats["prosody_decomposed"] += 1
            row["prosody_or_stress"] = new_prosody

            writer.writerow(row)

    return stats


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Decompose palatalized/labialized compound tokens in TSV files"
    )
    ap.add_argument("--input", nargs="+", required=True, help="Input TSV file(s)")
    ap.add_argument("--output", nargs="+", required=True, help="Output TSV file(s)")
    args = ap.parse_args()

    if len(args.input) != len(args.output):
        print("Error: --input and --output must have the same number of paths")
        sys.exit(1)

    print(f"Decomposition map ({len(ALL_DECOMPOSE)} entries):")
    for src, dst in sorted(ALL_DECOMPOSE.items()):
        print(f"  {src} -> {' '.join(dst)}")

    for inp, out in zip(args.input, args.output):
        print(f"\nProcessing: {inp} -> {out}")
        stats = process_tsv(inp, out)
        print(f"  Rows: {stats['rows']:,}")
        print(f"  Phones decomposed: {stats['phones_decomposed']:,}")
        print(f"  Prosody decomposed: {stats['prosody_decomposed']:,}")

    print("\nDone.")


if __name__ == "__main__":
    main()
