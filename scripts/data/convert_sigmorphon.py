#!/usr/bin/env python3
"""
Convert SIGMORPHON 2021 Japanese G2P data to evaluation format.

SIGMORPHON 2021 Task 1 uses IPA transcription similar to WikiPron.
This script reuses the IPA normalization from convert_wikipron.py.

Input format: grapheme (hiragana) \t IPA phones (space-separated)
Output format: ja \t grapheme \t phones \t prosody \t is_oov

Reference: https://github.com/sigmorphon/2021-task1
"""

import argparse
from pathlib import Path

# Import IPA conversion from wikipron converter
from convert_wikipron import convert_ipa_to_phones


def convert_sigmorphon_file(input_path: Path, output_path: Path, max_samples: int | None = None) -> dict:
    """
    Convert SIGMORPHON TSV to evaluation format.

    Args:
        input_path: Path to SIGMORPHON TSV
        output_path: Path to output TSV
        max_samples: Maximum number of samples (None for all)

    Returns:
        Statistics dict
    """
    stats = {
        "total": 0,
        "converted": 0,
        "skipped": 0,
    }

    with open(input_path, "r", encoding="utf-8") as f_in, \
         open(output_path, "w", encoding="utf-8") as f_out:

        # Write header
        f_out.write("lang\tgrapheme\tphones\tprosody_or_stress\tis_oov\n")

        for line in f_in:
            line = line.strip()
            if not line:
                continue

            parts = line.split("\t")
            if len(parts) != 2:
                stats["skipped"] += 1
                continue

            grapheme, ipa = parts
            stats["total"] += 1

            # Convert IPA to model phones
            try:
                phones = convert_ipa_to_phones(ipa)

                # Validate: check for empty result
                if not phones.strip():
                    stats["skipped"] += 1
                    continue

                # Write in evaluation format
                # Format: ja \t grapheme \t phones \t prosody \t is_oov
                # Prosody is empty (SIGMORPHON doesn't have it)
                # is_oov = 1 (treat all as OOV for fair eval)
                f_out.write(f"ja\t{grapheme}\t{phones}\t\t1\n")
                stats["converted"] += 1

                if max_samples and stats["converted"] >= max_samples:
                    break

            except Exception as e:
                print(f"Error converting '{grapheme}': {e}")
                stats["skipped"] += 1

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Convert SIGMORPHON 2021 Japanese G2P data to evaluation format"
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        required=True,
        help="Input SIGMORPHON TSV file"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        required=True,
        help="Output evaluation TSV file"
    )
    parser.add_argument(
        "--max-samples", "-n",
        type=int,
        default=None,
        help="Maximum number of samples to convert"
    )

    args = parser.parse_args()

    print(f"Converting SIGMORPHON: {args.input}")
    stats = convert_sigmorphon_file(args.input, args.output, args.max_samples)

    print(f"\nConversion complete:")
    print(f"  Total lines: {stats['total']}")
    print(f"  Converted: {stats['converted']}")
    print(f"  Skipped: {stats['skipped']}")
    print(f"\nOutput written to: {args.output}")


if __name__ == "__main__":
    main()
