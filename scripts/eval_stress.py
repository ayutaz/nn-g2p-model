#!/usr/bin/env python3
import argparse
import csv
from typing import List


def _levenshtein(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(
                dp[j] + 1,
                dp[j - 1] + 1,
                prev + cost,
            )
            prev = cur
    return dp[n]


def _read_tsv(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compute stress error rate from ref/hyp TSV files."
    )
    ap.add_argument("--ref", required=True, help="Reference TSV")
    ap.add_argument("--hyp", required=True, help="Hypothesis TSV")
    ap.add_argument("--ref-col", default="prosody_or_stress", help="Reference column")
    ap.add_argument("--hyp-col", default="prosody_or_stress", help="Hypothesis column")
    args = ap.parse_args()

    ref_rows = _read_tsv(args.ref)
    hyp_rows = _read_tsv(args.hyp)
    if len(ref_rows) != len(hyp_rows):
        raise SystemExit("ref and hyp row counts differ")

    total_dist = 0
    total_len = 0
    for r, h in zip(ref_rows, hyp_rows):
        r_toks = r[args.ref_col].strip().split()
        h_toks = h[args.hyp_col].strip().split()
        total_dist += _levenshtein(r_toks, h_toks)
        total_len += len(r_toks)

    ser = total_dist / total_len if total_len else 0.0
    acc = 1.0 - ser
    print(f"Stress Error Rate: {ser:.6f} ({total_dist}/{total_len})")
    print(f"Stress Accuracy: {acc:.6f}")


if __name__ == "__main__":
    main()
