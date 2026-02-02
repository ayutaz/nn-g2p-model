#!/usr/bin/env python3
import argparse
import csv
import os
from collections import Counter
from typing import Iterable, List


def _read_tsv(paths: List[str]) -> List[dict]:
    rows: List[dict] = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            rows.extend(list(reader))
    return rows


def _write_vocab(path: str, tokens: Iterable[str], specials: List[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    seen = set()
    with open(path, "w", encoding="utf-8") as f:
        for tok in specials:
            if tok in seen:
                continue
            seen.add(tok)
            f.write(tok + "\n")
        for tok in tokens:
            if tok in seen:
                continue
            seen.add(tok)
            f.write(tok + "\n")


def _sorted_tokens(counter: Counter, sort: str) -> List[str]:
    if sort == "freq":
        return [t for t, _ in counter.most_common()]
    return sorted(counter.keys())


def main() -> None:
    ap = argparse.ArgumentParser(description="Build vocab files from TSV datasets")
    ap.add_argument("--input", nargs="+", required=True, help="Input TSV files")
    ap.add_argument("--lang", required=True, help="Language tag for output file names")
    ap.add_argument("--out-dir", default="configs/vocab", help="Output directory")
    ap.add_argument("--grapheme-col", default="grapheme", help="Grapheme column")
    ap.add_argument("--phones-col", default="phones", help="Phones column")
    ap.add_argument(
        "--prosody-col", default="prosody_or_stress", help="Prosody/stress column"
    )
    ap.add_argument(
        "--special",
        action="append",
        default=["<pad>", "<unk>", "<s>", "</s>"],
        help="Special token (repeatable)",
    )
    ap.add_argument(
        "--sort",
        choices=["freq", "alpha"],
        default="freq",
        help="Sort tokens by frequency or alphabetically",
    )
    args = ap.parse_args()

    rows = _read_tsv(args.input)
    grapheme_counter: Counter = Counter()
    phones_counter: Counter = Counter()
    prosody_counter: Counter = Counter()

    for row in rows:
        grapheme_counter.update(list(row[args.grapheme_col]))
        phones_counter.update(row[args.phones_col].split())
        prosody_counter.update(row[args.prosody_col].split())

    grapheme_tokens = _sorted_tokens(grapheme_counter, args.sort)
    phones_tokens = _sorted_tokens(phones_counter, args.sort)
    prosody_tokens = _sorted_tokens(prosody_counter, args.sort)

    _write_vocab(
        os.path.join(args.out_dir, f"{args.lang}_grapheme.txt"),
        grapheme_tokens,
        args.special,
    )
    _write_vocab(
        os.path.join(args.out_dir, f"{args.lang}_phones.txt"),
        phones_tokens,
        args.special,
    )
    _write_vocab(
        os.path.join(args.out_dir, f"{args.lang}_prosody_or_stress.txt"),
        prosody_tokens,
        args.special,
    )

    print(
        f"Wrote vocab files for {args.lang} to {args.out_dir} "
        f"({len(grapheme_tokens)} graphemes, {len(phones_tokens)} phones, "
        f"{len(prosody_tokens)} prosody/stress tokens)"
    )


if __name__ == "__main__":
    main()
