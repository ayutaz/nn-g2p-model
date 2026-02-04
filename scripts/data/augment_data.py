#!/usr/bin/env python3
"""
Data augmentation for G2P training.

Augmentation strategies:
1. Reading hint insertion: 「生花」→「生花（せいか）」
2. Hiragana/Katakana variations: 「スピーチ」→「すぴーち」
3. Normalization variations: 「ヴァイオリン」→「バイオリン」
"""
import argparse
import csv
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Katakana to Hiragana mapping
KATA_TO_HIRA = str.maketrans(
    "ァアィイゥウェエォオカガキギクグケゲコゴサザシジスズセゼソゾ"
    "タダチヂッツヅテデトドナニヌネノハバパヒビピフブプヘベペホボポ"
    "マミムメモャヤュユョヨラリルレロワヲンヴー",
    "ぁあぃいぅうぇえぉおかがきぎくぐけげこごさざしじすずせぜそぞ"
    "ただちぢっつづてでとどなにぬねのはばぱひびぴふぶぷへべぺほぼぽ"
    "まみむめもゃやゅゆょよらりるれろわをんゔー"
)

# Hiragana to Katakana mapping
HIRA_TO_KATA = str.maketrans(
    "ぁあぃいぅうぇえぉおかがきぎくぐけげこごさざしじすずせぜそぞ"
    "ただちぢっつづてでとどなにぬねのはばぱひびぴふぶぷへべぺほぼぽ"
    "まみむめもゃやゅゆょよらりるれろわをんゔー",
    "ァアィイゥウェエォオカガキギクグケゲコゴサザシジスズセゼソゾ"
    "タダチヂッツヅテデトドナニヌネノハバパヒビピフブプヘベペホボポ"
    "マミムメモャヤュユョヨラリルレロワヲンヴー"
)


def is_katakana_only(text: str) -> bool:
    """Check if text contains only katakana and common symbols."""
    return bool(re.match(r"^[ァ-ヴー・]+$", text))


def is_hiragana_only(text: str) -> bool:
    """Check if text contains only hiragana and common symbols."""
    return bool(re.match(r"^[ぁ-ゔー]+$", text))


def contains_kanji(text: str) -> bool:
    """Check if text contains kanji characters."""
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def katakana_to_hiragana(text: str) -> str:
    """Convert katakana to hiragana."""
    return text.translate(KATA_TO_HIRA)


def hiragana_to_katakana(text: str) -> str:
    """Convert hiragana to katakana."""
    return text.translate(HIRA_TO_KATA)


def phones_to_reading(phones: str) -> str:
    """
    Convert phone sequence to reading (hiragana).

    This is a simplified conversion - assumes phones are already
    in a form that maps to kana.
    """
    # IPA to hiragana mapping for Japanese
    ipa_to_kana = {
        "a": "あ", "i": "い", "u": "う", "e": "え", "o": "お",
        "ka": "か", "ki": "き", "ku": "く", "ke": "け", "ko": "こ",
        "ga": "が", "gi": "ぎ", "gu": "ぐ", "ge": "げ", "go": "ご",
        "sa": "さ", "shi": "し", "su": "す", "se": "せ", "so": "そ",
        "za": "ざ", "ji": "じ", "zu": "ず", "ze": "ぜ", "zo": "ぞ",
        "ta": "た", "chi": "ち", "tsu": "つ", "te": "て", "to": "と",
        "da": "だ", "di": "ぢ", "du": "づ", "de": "で", "do": "ど",
        "na": "な", "ni": "に", "nu": "ぬ", "ne": "ね", "no": "の",
        "ha": "は", "hi": "ひ", "fu": "ふ", "he": "へ", "ho": "ほ",
        "ba": "ば", "bi": "び", "bu": "ぶ", "be": "べ", "bo": "ぼ",
        "pa": "ぱ", "pi": "ぴ", "pu": "ぷ", "pe": "ぺ", "po": "ぽ",
        "ma": "ま", "mi": "み", "mu": "む", "me": "め", "mo": "も",
        "ya": "や", "yu": "ゆ", "yo": "よ",
        "ra": "ら", "ri": "り", "ru": "る", "re": "れ", "ro": "ろ",
        "wa": "わ", "wo": "を", "N": "ん",
        "kya": "きゃ", "kyu": "きゅ", "kyo": "きょ",
        "gya": "ぎゃ", "gyu": "ぎゅ", "gyo": "ぎょ",
        "sha": "しゃ", "shu": "しゅ", "sho": "しょ",
        "ja": "じゃ", "ju": "じゅ", "jo": "じょ",
        "cha": "ちゃ", "chu": "ちゅ", "cho": "ちょ",
        "nya": "にゃ", "nyu": "にゅ", "nyo": "にょ",
        "hya": "ひゃ", "hyu": "ひゅ", "hyo": "ひょ",
        "bya": "びゃ", "byu": "びゅ", "byo": "びょ",
        "pya": "ぴゃ", "pyu": "ぴゅ", "pyo": "ぴょ",
        "mya": "みゃ", "myu": "みゅ", "myo": "みょ",
        "rya": "りゃ", "ryu": "りゅ", "ryo": "りょ",
        # Small kana
        "Q": "っ",  # geminate consonant marker
    }

    phones_list = phones.split()
    result = []

    i = 0
    while i < len(phones_list):
        # Try 2-phone combinations first (for palatalized sounds)
        if i + 1 < len(phones_list):
            combo = phones_list[i] + phones_list[i + 1]
            if combo in ipa_to_kana:
                result.append(ipa_to_kana[combo])
                i += 2
                continue

        phone = phones_list[i]
        if phone in ipa_to_kana:
            result.append(ipa_to_kana[phone])
        elif phone == "cl":  # closure/geminate
            result.append("っ")
        # Skip unknown phones
        i += 1

    return "".join(result)


def create_reading_hint(grapheme: str, phones: str) -> str:
    """
    Create reading hint format: 「生花」→「生花（せいか）」

    Only for words containing kanji.
    """
    if not contains_kanji(grapheme):
        return grapheme

    reading = phones_to_reading(phones)
    if reading:
        return f"{grapheme}（{reading}）"
    return grapheme


def augment_sample(
    grapheme: str,
    phones: str,
    prosody: str,
    augment_types: List[str],
    prob: float = 0.5,
) -> List[Tuple[str, str, str]]:
    """
    Generate augmented versions of a sample.

    Args:
        grapheme: Original grapheme
        phones: Phone sequence
        prosody: Prosody sequence
        augment_types: List of augmentation types to apply
        prob: Probability of applying each augmentation

    Returns:
        List of (augmented_grapheme, phones, prosody) tuples
    """
    augmented = []

    for aug_type in augment_types:
        if random.random() > prob:
            continue

        if aug_type == "reading_hint" and contains_kanji(grapheme):
            new_grapheme = create_reading_hint(grapheme, phones)
            if new_grapheme != grapheme:
                augmented.append((new_grapheme, phones, prosody))

        elif aug_type == "kata_to_hira" and is_katakana_only(grapheme):
            new_grapheme = katakana_to_hiragana(grapheme)
            augmented.append((new_grapheme, phones, prosody))

        elif aug_type == "hira_to_kata" and is_hiragana_only(grapheme):
            new_grapheme = hiragana_to_katakana(grapheme)
            augmented.append((new_grapheme, phones, prosody))

    return augmented


def augment_dataset(
    input_path: str,
    output_path: str,
    augment_types: Optional[List[str]] = None,
    prob: float = 0.5,
    include_original: bool = True,
    seed: int = 42,
) -> Tuple[int, int]:
    """
    Augment dataset with various transformations.

    Args:
        input_path: Input TSV file
        output_path: Output TSV file
        augment_types: List of augmentation types
        prob: Probability of applying each augmentation
        include_original: Whether to include original samples
        seed: Random seed

    Returns:
        Tuple of (original_count, augmented_count)
    """
    if augment_types is None:
        augment_types = ["reading_hint", "kata_to_hira"]

    random.seed(seed)

    original_count = 0
    augmented_count = 0

    # Create output directory if needed
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as f_in:
        reader = csv.DictReader(f_in, delimiter="\t")
        fieldnames = reader.fieldnames or []

        with open(output_path, "w", encoding="utf-8", newline="") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()

            for row in reader:
                original_count += 1

                # Write original sample
                if include_original:
                    writer.writerow(row)

                # Generate augmented samples
                augmented = augment_sample(
                    row["grapheme"],
                    row["phones"],
                    row["prosody_or_stress"],
                    augment_types,
                    prob,
                )

                for aug_grapheme, aug_phones, aug_prosody in augmented:
                    aug_row = row.copy()
                    aug_row["grapheme"] = aug_grapheme
                    aug_row["phones"] = aug_phones
                    aug_row["prosody_or_stress"] = aug_prosody
                    writer.writerow(aug_row)
                    augmented_count += 1

    return original_count, augmented_count


def main():
    parser = argparse.ArgumentParser(
        description="Augment G2P training data"
    )
    parser.add_argument(
        "--input", "-i", required=True, help="Input TSV file"
    )
    parser.add_argument(
        "--output", "-o", required=True, help="Output TSV file"
    )
    parser.add_argument(
        "--augment-types", "-a", nargs="+",
        choices=["reading_hint", "kata_to_hira", "hira_to_kata"],
        default=["reading_hint", "kata_to_hira"],
        help="Augmentation types to apply"
    )
    parser.add_argument(
        "--prob", "-p", type=float, default=0.5,
        help="Probability of applying each augmentation"
    )
    parser.add_argument(
        "--no-original", action="store_true",
        help="Don't include original samples in output"
    )
    parser.add_argument(
        "--seed", "-s", type=int, default=42,
        help="Random seed"
    )

    args = parser.parse_args()

    original, augmented = augment_dataset(
        args.input,
        args.output,
        augment_types=args.augment_types,
        prob=args.prob,
        include_original=not args.no_original,
        seed=args.seed,
    )

    total = original + augmented if not args.no_original else augmented
    print(f"Augmentation complete:")
    print(f"  Original samples: {original:,}")
    print(f"  Augmented samples: {augmented:,}")
    print(f"  Total output samples: {total:,}")
    print(f"  Output: {args.output}")


if __name__ == "__main__":
    main()
