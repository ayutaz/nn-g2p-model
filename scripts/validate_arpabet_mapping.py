#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict


def read_mapping(path):
    mapping = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, val = line.split("\t")
            if key in mapping:
                raise SystemExit(f"duplicate key: {key}")
            mapping[key] = val
    return mapping


def read_arpabet_tokens(path, col="arpabet"):
    tokens = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None:
            raise SystemExit("example TSV must have a header row")
        if col not in reader.fieldnames:
            available = ", ".join(reader.fieldnames)
            raise SystemExit(f"column '{col}' not found. available: {available}")
        for row in reader:
            arp = row[col]
            tokens.extend(arp.strip().split())
    return tokens


def main():
    ap = argparse.ArgumentParser(description="Validate ARPAbet→IPA mapping coverage")
    ap.add_argument("--map", required=True, help="Mapping TSV")
    ap.add_argument("--examples", help="Example TSV with ARPAbet column")
    ap.add_argument("--col", default="arpabet", help="ARPAbet column name")
    args = ap.parse_args()

    mapping = read_mapping(args.map)
    print(f"mapping entries: {len(mapping)}")

    if args.examples:
        tokens = read_arpabet_tokens(args.examples, args.col)
        missing = sorted({t for t in tokens if t not in mapping})
        print(f"example tokens: {len(set(tokens))}")
        print(f"missing tokens: {len(missing)}")
        if missing:
            print("missing list:")
            for t in missing:
                print(f"- {t}")

    stress_keys = [k for k in mapping if k[-1:] in {"0", "1", "2"}]
    print(f"stress-marked keys: {len(stress_keys)}")

    ipa_lengths = defaultdict(int)
    for v in mapping.values():
        ipa_lengths[len(v)] += 1
    print("ipa length distribution:")
    for k in sorted(ipa_lengths):
        print(f"  {k}: {ipa_lengths[k]}")


if __name__ == "__main__":
    main()
