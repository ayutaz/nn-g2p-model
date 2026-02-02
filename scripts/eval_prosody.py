#!/usr/bin/env python3
import argparse
import csv
from typing import List, Set, Tuple

PROSODY_DEFAULT = "^$?_#[]"


def _read_tsv(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader)


def _prosody_indices(tokens: List[str], symbols: Set[str]) -> Set[Tuple[int, str]]:
    return {(i, t) for i, t in enumerate(tokens) if t in symbols}


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compute prosody symbol F1 from ref/hyp TSV files."
    )
    ap.add_argument("--ref", required=True, help="Reference TSV")
    ap.add_argument("--hyp", required=True, help="Hypothesis TSV")
    ap.add_argument("--ref-col", default="prosody_or_stress", help="Reference column")
    ap.add_argument("--hyp-col", default="prosody_or_stress", help="Hypothesis column")
    ap.add_argument("--symbols", default=PROSODY_DEFAULT, help="Prosody symbols")
    args = ap.parse_args()

    symbols = set(args.symbols)

    ref_rows = _read_tsv(args.ref)
    hyp_rows = _read_tsv(args.hyp)
    if len(ref_rows) != len(hyp_rows):
        raise SystemExit("ref and hyp row counts differ")

    tp = fp = fn = 0
    for r, h in zip(ref_rows, hyp_rows):
        r_tokens = r[args.ref_col].strip().split()
        h_tokens = h[args.hyp_col].strip().split()
        r_set = _prosody_indices(r_tokens, symbols)
        h_set = _prosody_indices(h_tokens, symbols)
        tp += len(r_set & h_set)
        fp += len(h_set - r_set)
        fn += len(r_set - h_set)

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    print(f"Prosody F1: {f1:.6f} (P={precision:.6f}, R={recall:.6f})")


if __name__ == "__main__":
    main()
