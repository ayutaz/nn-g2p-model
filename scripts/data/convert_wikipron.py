#!/usr/bin/env python3
"""
Convert WikiPron Japanese data to evaluation format for G2P model.

WikiPron uses narrow IPA transcription with diacritics.
Our model uses a simplified phone set based on pyopenjtalk.

This script:
1. Reads WikiPron TSV (grapheme \t IPA)
2. Normalizes IPA to model phone format
3. Outputs evaluation TSV (ja \t grapheme \t phones \t [empty] \t 0)
"""

import argparse
import unicodedata
import re
from pathlib import Path


# WikiPron IPA to model phone mapping
# WikiPron uses narrow transcription, model uses broad
IPA_TO_PHONE = {
    # Vowels (remove diacritics)
    "a̠": "a",
    "i": "i",
    "ɯ̟ᵝ": "u",
    "ɯ": "u",
    "ɯᵝ": "u",
    "e̞": "e",
    "o̞": "o",
    "ɨᵝ": "u",  # Compressed/devoiced u
    "ɨ": "u",
    "ɨᵝː": "u u",  # Devoiced long u (compressed)
    "ɨː": "u u",    # Devoiced long u

    # Long vowels (represented with ː)
    "aː": "a a",
    "iː": "i i",
    "ɯː": "u u",
    "eː": "e e",
    "oː": "o o",
    "a̠ː": "a a",
    "e̞ː": "e e",
    "o̞ː": "o o",
    "ɯ̟ᵝː": "u u",

    # Consonants
    "k": "k",
    "kʲ": "ky",
    "ɡ": "g",
    "ɡʲ": "gy",
    "s": "s",
    "z": "z",
    "t": "t",
    "d": "d",
    "n": "n",
    "nʲ": "ny",
    "h": "h",
    "hʲ": "hy",
    "b": "b",
    "bʲ": "by",
    "p": "p",
    "pʲ": "py",
    "m": "m",
    "mʲ": "my",
    "j": "y",
    "ɾ": "r",
    "ɾʲ": "ry",
    "w": "w",
    "ɰᵝ": "w",
    "ɰ": "w",
    "ɰ̃": "N",     # Nasalized velar approximant = moraic nasal allophone before vowels

    # Affricates
    "t͡s": "ts",
    "ts": "ts",
    "t͡ɕ": "ch",
    "tɕ": "ch",
    "d͡z": "z",
    "dz": "z",
    "d͡ʑ": "j",
    "dʑ": "j",

    # Fricatives
    "ɕ": "sh",
    "ʑ": "j",
    "ɸ": "f",
    "ç": "hy",

    # Nasals
    "ɴ": "N",
    "ŋ": "N",  # Velar nasal allophone
    "ŋʲ": "N",  # Palatalized velar nasal
    "ɲ": "ny",  # Palatal nasal

    # Gemination marker (っ)
    "ʔ": "cl",  # Glottal stop for gemination

    # Nasalized vowels (remove nasalization)
    "ã̠": "a",
    "ã": "a",
    "ĩ": "i",
    "ũ": "u",
    "ẽ̞": "e",
    "ẽ": "e",
    "õ̞": "o",
    "õ": "o",

    # Special
    "v": "b",  # Japanese doesn't have /v/, use /b/
}

# Additional patterns for composite sounds
COMPOSITE_PATTERNS = [
    # Gemination (consonant doubling indicated by repetition or special marks)
    (r"kk", "cl k"),
    (r"ss", "cl s"),
    (r"tt", "cl t"),
    (r"pp", "cl p"),
    (r"tɕɕ", "cl ch"),
    (r"t͡ɕt͡ɕ", "cl ch"),
]


def normalize_unicode(text: str) -> str:
    """Normalize Unicode to NFC form."""
    return unicodedata.normalize("NFC", text)


def convert_ipa_to_phones(ipa_str: str) -> str:
    """
    Convert WikiPron IPA string to model phone sequence.

    Args:
        ipa_str: Space-separated IPA phones from WikiPron

    Returns:
        Space-separated phones in model format
    """
    # Normalize Unicode
    ipa_str = normalize_unicode(ipa_str)

    # Split by space
    ipa_phones = ipa_str.split()

    phones = []
    i = 0
    while i < len(ipa_phones):
        phone = ipa_phones[i]

        # Check for long vowel marker on next phone
        if i + 1 < len(ipa_phones) and ipa_phones[i + 1] == "ː":
            # Combine with length marker
            phone = phone + "ː"
            i += 1

        # Try direct mapping
        if phone in IPA_TO_PHONE:
            result = IPA_TO_PHONE[phone]
            phones.append(result)
        else:
            # Try decomposing the phone
            converted = convert_single_phone(phone)
            if converted:
                phones.append(converted)
            else:
                # Unknown phone - skip with warning on first occurrence
                if not hasattr(convert_ipa_to_phones, "_warned"):
                    convert_ipa_to_phones._warned = set()
                if phone not in convert_ipa_to_phones._warned:
                    print(f"Warning: Unknown IPA phone '{phone}' (U+{ord(phone[0]):04X})")
                    convert_ipa_to_phones._warned.add(phone)
                # Try basic fallback
                phones.append(phone_fallback(phone))

        i += 1

    # Join and normalize spaces
    result = " ".join(phones)
    # Handle cases where mapping produced multiple phones
    result = " ".join(result.split())

    return result


def convert_single_phone(phone: str) -> str | None:
    """Try to convert a single IPA phone by decomposition."""
    # Remove common diacritics and try again
    cleaned = phone

    # Remove diacritics
    diacritics = [
        "\u0320",  # Minus sign below (retracted)
        "\u031f",  # Plus sign below (advanced)
        "\u0339",  # Right half ring below (more rounded)
        "\u031c",  # Left half ring below (less rounded)
        "\u0303",  # Tilde above (nasalized)
        "\u02b2",  # Modifier letter small j (palatalized)
        "\u02d0",  # Length mark
        "\u031e",  # Down tack below (lowered)
        "\u031d",  # Up tack below (raised)
        "\u0334",  # Tilde overlay (velarized)
        "\u0329",  # Syllabic
    ]

    for d in diacritics:
        cleaned = cleaned.replace(d, "")

    if cleaned in IPA_TO_PHONE:
        return IPA_TO_PHONE[cleaned]

    # Try without any modifiers
    base = cleaned[0] if cleaned else ""
    base_map = {
        "a": "a", "i": "i", "u": "u", "e": "e", "o": "o",
        "k": "k", "g": "g", "s": "s", "z": "z", "t": "t",
        "d": "d", "n": "n", "h": "h", "b": "b", "p": "p",
        "m": "m", "r": "r", "w": "w", "j": "y", "ɾ": "r",
        "ɸ": "f", "ɕ": "sh", "ʑ": "j", "ç": "hy",
    }

    if base in base_map:
        return base_map[base]

    return None


def phone_fallback(phone: str) -> str:
    """Last resort fallback for unknown phones."""
    # Map to closest known phone or skip
    fallbacks = {
        "ɾ": "r",
        "ɡ": "g",
        "ɴ": "N",
        "ŋ": "N",
        "ɕ": "sh",
        "ʑ": "j",
        "ɸ": "f",
        "ç": "hy",
        "ɲ": "ny",
        "ɰ": "w",
    }

    # Check first character
    if phone and phone[0] in fallbacks:
        return fallbacks[phone[0]]

    # Return as-is (will likely cause eval issues but preserves data)
    return phone


def convert_wikipron_file(input_path: Path, output_path: Path, max_samples: int | None = None) -> dict:
    """
    Convert WikiPron TSV to evaluation format.

    Args:
        input_path: Path to WikiPron TSV
        output_path: Path to output TSV
        max_samples: Maximum number of samples (None for all)

    Returns:
        Statistics dict
    """
    stats = {
        "total": 0,
        "converted": 0,
        "skipped": 0,
        "unique_graphemes": set(),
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

            # Skip duplicates
            if grapheme in stats["unique_graphemes"]:
                stats["skipped"] += 1
                continue
            stats["unique_graphemes"].add(grapheme)

            # Convert IPA to model phones
            try:
                phones = convert_ipa_to_phones(ipa)

                # Validate: check for empty result
                if not phones.strip():
                    stats["skipped"] += 1
                    continue

                # Write in evaluation format
                # Format: ja \t grapheme \t phones \t prosody \t is_oov
                # Prosody is empty (WikiPron doesn't have it)
                # is_oov = 1 (treat all as OOV for fair eval)
                f_out.write(f"ja\t{grapheme}\t{phones}\t\t1\n")
                stats["converted"] += 1

                if max_samples and stats["converted"] >= max_samples:
                    break

            except Exception as e:
                print(f"Error converting '{grapheme}': {e}")
                stats["skipped"] += 1

    stats["unique_graphemes"] = len(stats["unique_graphemes"])
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Convert WikiPron Japanese to G2P evaluation format"
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        required=True,
        help="Input WikiPron TSV file"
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

    print(f"Converting WikiPron: {args.input}")
    stats = convert_wikipron_file(args.input, args.output, args.max_samples)

    print(f"\nConversion complete:")
    print(f"  Total lines: {stats['total']}")
    print(f"  Converted: {stats['converted']}")
    print(f"  Skipped: {stats['skipped']}")
    print(f"  Unique graphemes: {stats['unique_graphemes']}")
    print(f"\nOutput written to: {args.output}")


if __name__ == "__main__":
    main()
