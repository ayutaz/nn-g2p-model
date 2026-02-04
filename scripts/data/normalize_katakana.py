#!/usr/bin/env python3
"""
Katakana normalization for G2P training data.

Normalizes katakana variations to standard forms:
- ヴァ→バ, ヴィ→ビ, etc.
- Optional: ティ→チ, ディ→ヂ (foreign sound normalization)
"""
import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Standard normalization: ヴ-series to B-series
NORMALIZE_VU: Dict[str, str] = {
    "ヴァ": "バ",
    "ヴィ": "ビ",
    "ヴ": "ブ",
    "ヴェ": "ベ",
    "ヴォ": "ボ",
    "ゔぁ": "ば",
    "ゔぃ": "び",
    "ゔ": "ぶ",
    "ゔぇ": "べ",
    "ゔぉ": "ぼ",
}

# Extended foreign sound normalization (optional)
NORMALIZE_FOREIGN: Dict[str, str] = {
    # Ti/Di sounds
    "ティ": "チ",
    "ディ": "ヂ",
    "てぃ": "ち",
    "でぃ": "ぢ",
    # Tu/Du sounds
    "トゥ": "ツ",
    "ドゥ": "ヅ",
    "とぅ": "つ",
    "どぅ": "づ",
    # Fa/Fi/Fe/Fo sounds
    "ファ": "ハ",
    "フィ": "ヒ",
    "フェ": "ヘ",
    "フォ": "ホ",
    "ふぁ": "は",
    "ふぃ": "ひ",
    "ふぇ": "へ",
    "ふぉ": "ほ",
    # Wi/We/Wo sounds
    "ウィ": "イ",
    "ウェ": "エ",
    "ウォ": "オ",
    "うぃ": "い",
    "うぇ": "え",
    "うぉ": "お",
    # Tsa/Tsi/Tse/Tso sounds
    "ツァ": "サ",
    "ツィ": "シ",
    "ツェ": "セ",
    "ツォ": "ソ",
    # Je sound
    "ジェ": "ゼ",
    "じぇ": "ぜ",
    # Che sound
    "チェ": "セ",
    "ちぇ": "せ",
    # She sound (シェ is common enough to keep as is usually)
}

# Small kana normalization
NORMALIZE_SMALL_KANA: Dict[str, str] = {
    "ァ": "ア",
    "ィ": "イ",
    "ゥ": "ウ",
    "ェ": "エ",
    "ォ": "オ",
    "ぁ": "あ",
    "ぃ": "い",
    "ぅ": "う",
    "ぇ": "え",
    "ぉ": "お",
}

# Long vowel normalization (optional)
NORMALIZE_LONG_VOWEL: Dict[str, str] = {
    "アー": "アア",
    "イー": "イイ",
    "ウー": "ウウ",
    "エー": "エイ",  # or エエ
    "オー": "オウ",  # or オオ
    "あー": "ああ",
    "いー": "いい",
    "うー": "うう",
    "えー": "えい",
    "おー": "おう",
}


def build_normalize_table(
    include_vu: bool = True,
    include_foreign: bool = False,
    include_small_kana: bool = False,
    include_long_vowel: bool = False,
    custom_mappings: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """
    Build normalization table from selected options.

    Args:
        include_vu: Include ヴ→ブ normalization
        include_foreign: Include foreign sound normalization (ティ→チ etc.)
        include_small_kana: Normalize small kana to full-size
        include_long_vowel: Normalize long vowels
        custom_mappings: Additional custom mappings

    Returns:
        Combined normalization dictionary
    """
    table = {}

    if include_vu:
        table.update(NORMALIZE_VU)
    if include_foreign:
        table.update(NORMALIZE_FOREIGN)
    if include_small_kana:
        table.update(NORMALIZE_SMALL_KANA)
    if include_long_vowel:
        table.update(NORMALIZE_LONG_VOWEL)
    if custom_mappings:
        table.update(custom_mappings)

    return table


def normalize_text(text: str, table: Dict[str, str]) -> str:
    """
    Apply normalization table to text.

    Applies longest match first to handle overlapping patterns.
    """
    if not table:
        return text

    # Sort by length descending for longest match first
    sorted_keys = sorted(table.keys(), key=len, reverse=True)

    result = text
    for key in sorted_keys:
        result = result.replace(key, table[key])

    return result


def normalize_sample(
    grapheme: str,
    phones: str,
    prosody: str,
    table: Dict[str, str],
) -> Tuple[str, str, str]:
    """
    Normalize a sample's grapheme.

    Note: phones and prosody are kept as-is since they should already
    be in canonical form.
    """
    return normalize_text(grapheme, table), phones, prosody


def analyze_normalization(
    input_path: str,
    table: Dict[str, str],
) -> Dict[str, int]:
    """
    Analyze how many samples would be affected by normalization.
    """
    stats = {
        "total": 0,
        "affected": 0,
    }

    # Count affected patterns
    pattern_counts: Dict[str, int] = {k: 0 for k in table.keys()}

    with open(input_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            stats["total"] += 1
            grapheme = row["grapheme"]

            affected = False
            for pattern in table.keys():
                if pattern in grapheme:
                    pattern_counts[pattern] += 1
                    affected = True

            if affected:
                stats["affected"] += 1

    # Add non-zero pattern counts to stats
    for pattern, count in pattern_counts.items():
        if count > 0:
            stats[f"pattern_{pattern}"] = count

    return stats


def normalize_dataset(
    input_path: str,
    output_path: str,
    table: Dict[str, str],
    create_variants: bool = False,
) -> Tuple[int, int, int]:
    """
    Normalize katakana in dataset.

    Args:
        input_path: Input TSV file
        output_path: Output TSV file
        table: Normalization table
        create_variants: If True, create both original and normalized versions

    Returns:
        Tuple of (total, normalized, variants_added)
    """
    total = 0
    normalized = 0
    variants_added = 0

    # Create output directory if needed
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as f_in:
        reader = csv.DictReader(f_in, delimiter="\t")
        fieldnames = reader.fieldnames or []

        with open(output_path, "w", encoding="utf-8", newline="") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()

            for row in reader:
                total += 1
                grapheme = row["grapheme"]

                # Apply normalization
                norm_grapheme, _, _ = normalize_sample(
                    grapheme, row["phones"], row["prosody_or_stress"], table
                )

                if create_variants and norm_grapheme != grapheme:
                    # Write both original and normalized
                    writer.writerow(row)

                    norm_row = row.copy()
                    norm_row["grapheme"] = norm_grapheme
                    writer.writerow(norm_row)
                    variants_added += 1
                    normalized += 1
                else:
                    # Replace original with normalized
                    if norm_grapheme != grapheme:
                        normalized += 1
                        row["grapheme"] = norm_grapheme
                    writer.writerow(row)

    return total, normalized, variants_added


def main():
    parser = argparse.ArgumentParser(
        description="Normalize katakana in G2P training data"
    )
    parser.add_argument(
        "--input", "-i", required=True, help="Input TSV file"
    )
    parser.add_argument(
        "--output", "-o", help="Output TSV file (required unless --analyze)"
    )
    parser.add_argument(
        "--analyze", "-a", action="store_true",
        help="Only analyze, don't write output"
    )
    parser.add_argument(
        "--no-vu", action="store_true",
        help="Don't normalize ヴ→ブ"
    )
    parser.add_argument(
        "--foreign", action="store_true",
        help="Also normalize foreign sounds (ティ→チ etc.)"
    )
    parser.add_argument(
        "--small-kana", action="store_true",
        help="Normalize small kana to full-size"
    )
    parser.add_argument(
        "--long-vowel", action="store_true",
        help="Normalize long vowels"
    )
    parser.add_argument(
        "--create-variants", "-v", action="store_true",
        help="Create both original and normalized versions"
    )

    args = parser.parse_args()

    # Build normalization table
    table = build_normalize_table(
        include_vu=not args.no_vu,
        include_foreign=args.foreign,
        include_small_kana=args.small_kana,
        include_long_vowel=args.long_vowel,
    )

    if args.analyze:
        stats = analyze_normalization(args.input, table)
        print("Normalization Analysis:")
        print(f"  Total samples: {stats['total']:,}")
        print(f"  Affected samples: {stats['affected']:,}")
        print(f"  Normalization patterns found:")
        for key, count in stats.items():
            if key.startswith("pattern_") and count > 0:
                pattern = key.replace("pattern_", "")
                print(f"    {pattern}: {count:,}")
        return

    if not args.output:
        print("Error: --output is required unless --analyze is specified")
        return

    total, normalized, variants = normalize_dataset(
        args.input,
        args.output,
        table,
        create_variants=args.create_variants,
    )

    print(f"Normalization complete:")
    print(f"  Total samples: {total:,}")
    print(f"  Normalized: {normalized:,}")
    if args.create_variants:
        print(f"  Variants added: {variants:,}")
        print(f"  Output samples: {total + variants:,}")
    print(f"  Output: {args.output}")


if __name__ == "__main__":
    main()
