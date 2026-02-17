#!/usr/bin/env python3
"""
Merge consecutive identical long vowels in TSV phone and prosody columns.

Converts:
  e e → e:
  o o → o:

Modifies both the phones column (column 3, 0-indexed column 2) and
the prosody column (column 4, 0-indexed column 3).  In the prosody
column, phone tokens may be separated by prosody markers (^ $ [ ] _ # ?);
the merge skips over these markers and keeps them in place.
"""

import argparse
import sys
from pathlib import Path
from typing import List


HEADER_PREFIX = "lang\tgrapheme\t"

# Vowels to merge when consecutive
MERGE_VOWELS = {"e", "o"}

# Prosody-only symbols (not phone tokens)
PROSODY_MARKERS = {"^", "$", "[", "]", "_", "#", "?"}


def merge_phone_tokens(tokens: List[str]) -> List[str]:
    """Merge consecutive identical vowels e e → e:, o o → o:."""
    result: List[str] = []
    i = 0
    while i < len(tokens):
        if (
            i + 1 < len(tokens)
            and tokens[i] in MERGE_VOWELS
            and tokens[i] == tokens[i + 1]
        ):
            result.append(f"{tokens[i]}:")
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result


def merge_prosody_tokens(tokens: List[str]) -> List[str]:
    """Merge consecutive identical vowel phone tokens in prosody sequence.

    Handles prosody markers between the vowels:
      'e [ e' → 'e: ['
      'o o'   → 'o:'
    """
    result: List[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] in MERGE_VOWELS:
            # Look ahead past any prosody markers to find the next phone token
            j = i + 1
            markers_between: List[str] = []
            while j < len(tokens) and tokens[j] in PROSODY_MARKERS:
                markers_between.append(tokens[j])
                j += 1
            # Check if the next phone token is the same vowel
            if j < len(tokens) and tokens[j] == tokens[i]:
                result.append(f"{tokens[i]}:")
                result.extend(markers_between)
                i = j + 1
            else:
                result.append(tokens[i])
                i += 1
        else:
            result.append(tokens[i])
            i += 1
    return result


def merge_tsv_line(line: str) -> str:
    """Process a single TSV line, merging both phones and prosody columns."""
    line = line.rstrip("\n")
    if line.startswith(HEADER_PREFIX) or line.startswith("lang\t"):
        return line
    parts = line.split("\t")
    if len(parts) < 3:
        return line
    # Column 2 is phones (0-indexed)
    phones_str = parts[2]
    tokens = phones_str.split()
    merged = merge_phone_tokens(tokens)
    parts[2] = " ".join(merged)
    # Column 3 is prosody (0-indexed) — merge phone tokens there too
    if len(parts) >= 4 and parts[3].strip():
        prosody_str = parts[3]
        prosody_tokens = prosody_str.split()
        merged_prosody = merge_prosody_tokens(prosody_tokens)
        parts[3] = " ".join(merged_prosody)
    return "\t".join(parts)


def process_file(path: Path, inplace: bool = False) -> int:
    """Process a TSV file. Returns count of merged tokens."""
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    merged_count = 0
    output_lines: List[str] = []
    for line in lines:
        original = line.rstrip("\n")
        processed = merge_tsv_line(original)
        if processed != original:
            merged_count += 1
        output_lines.append(processed + "\n")

    if inplace:
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(output_lines)
    else:
        for out_line in output_lines:
            sys.stdout.write(out_line)

    return merged_count


def main():
    parser = argparse.ArgumentParser(
        description="Merge consecutive long vowels (e e → e:, o o → o:) in TSV phone columns"
    )
    parser.add_argument(
        "files", nargs="+", type=Path, help="TSV files to process"
    )
    parser.add_argument(
        "--inplace", action="store_true", help="Modify files in place"
    )
    args = parser.parse_args()

    total = 0
    for path in args.files:
        if not path.exists():
            print(f"Warning: {path} not found, skipping", file=sys.stderr)
            continue
        count = process_file(path, inplace=args.inplace)
        total += count
        if args.inplace:
            print(f"{path}: {count} lines modified", file=sys.stderr)

    if args.inplace:
        print(f"Total: {total} lines modified", file=sys.stderr)


if __name__ == "__main__":
    main()
