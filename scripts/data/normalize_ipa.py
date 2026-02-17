#!/usr/bin/env python3
"""
Normalize IPA/phone sequences for fair comparison between WikiPron and model output.

This handles systematic differences in transcription conventions:
1. Palatalized consonants: 'ky' -> ['k', 'y'], 'ry' -> ['r', 'y'], etc.
2. Gemination: 'cl' -> 'Q', doubled consonants -> 'Q C'
3. Devoiced vowels: 'ɯ̟̊ᵝ' -> 'u', 'i̥' -> 'i'
4. Long vowels: 'aː' -> 'a a'
5. Moraic nasal normalization: 'ɴ' -> 'N'
6. Unicode diacritic stripping for consistent comparison
"""

import re
import unicodedata
from typing import Dict, List, Set, Tuple

# Palatalized consonant decomposition: single token -> two tokens
PALATALIZED_DECOMPOSE: Dict[str, List[str]] = {
    "ky": ["k", "y"],
    "gy": ["g", "y"],
    "ny": ["n", "y"],
    "hy": ["h", "y"],
    "by": ["b", "y"],
    "my": ["m", "y"],
    "ry": ["r", "y"],
    "py": ["p", "y"],
    "dy": ["d", "y"],
    "fy": ["f", "y"],
    "ty": ["t", "y"],
}

# Labialized consonant decomposition
LABIALIZED_DECOMPOSE: Dict[str, List[str]] = {
    "kw": ["k", "w"],
    "gw": ["g", "w"],
}

# Devoiced / modified vowel normalization
VOWEL_NORMALIZE: Dict[str, str] = {
    # Devoiced vowels (various Unicode representations)
    "ɯ̟̊ᵝ": "u",
    "ɯ̟ᵝ": "u",
    "ɯ̥": "u",
    "ɯ": "u",
    "ɯ̟": "u",
    "i̥": "i",
    "ɪ": "i",
    "ʊ": "u",
    "ɨ": "u",      # Close central unrounded vowel -> u
    # Long vowels with length mark
    "aː": "a:",
    "iː": "i:",
    "uː": "u:",
    "eː": "e:",
    "oː": "o:",
}

# Moraic nasal variants -> N
NASAL_NORMALIZE: Dict[str, str] = {
    "ɴ": "N",
    "ɲ": "ny",  # Palatalized nasal before /i/
}

# Consonant normalization
CONSONANT_NORMALIZE: Dict[str, str] = {
    "ɾ": "r",
    "ɸ": "f",
    "ç": "h",      # [ç] before /i/ -> h (model convention)
    "ɕ": "sh",
    "ʑ": "j",
    "ʃ": "sh",
    "ʒ": "j",
    "tɕ": "ch",
    "dʑ": "j",
    "dʒ": "j",
    "tʃ": "ch",
    "ts": "ts",
    "dz": "z",
    "ɡ": "g",      # IPA ɡ (U+0261) -> ASCII g
    "ʔ": "",        # Glottal stop - remove
    "ɰ": "w",      # Velar approximant -> w (WikiPron uses ɰ for Japanese /w/)
    "ɰ̃": "N",      # Nasalized velar approximant -> N (moraic nasal before vowels)
    "ŋ": "N",      # Velar nasal -> N (moraic nasal allophone)
}

# Geminate consonants that can appear doubled in WikiPron
GEMINATE_CONSONANTS: Set[str] = {"k", "s", "t", "p", "ch", "ts", "sh", "g", "d", "b", "z", "r", "n", "m", "h"}


def _strip_diacritics(phone: str) -> str:
    """Remove common IPA diacritics while preserving base character."""
    # Common combining diacritics to remove
    diacritics_to_remove = {
        '\u0325',  # COMBINING RING BELOW (voiceless)
        '\u031F',  # COMBINING PLUS SIGN BELOW (advanced)
        '\u0339',  # COMBINING RIGHT HALF RING BELOW (more rounded)
        '\u031E',  # COMBINING DOWN TACK BELOW (lowered)
        '\u031D',  # COMBINING UP TACK BELOW (raised)
        '\u0330',  # COMBINING TILDE BELOW (creaky)
        '\u0324',  # COMBINING DIAERESIS BELOW (breathy)
        '\u032A',  # COMBINING BRIDGE BELOW (dental)
        '\u033A',  # COMBINING INVERTED BRIDGE BELOW (apical)
        '\u033B',  # COMBINING SQUARE BELOW (laminal)
        '\u033C',  # COMBINING SEAGULL BELOW (linguolabial)
        '\u0320',  # COMBINING MINUS SIGN BELOW (retracted)
    }
    # Superscript modifiers to remove
    superscripts_to_remove = {
        'ᵝ',  # Superscript beta (compressed)
        'ʰ',  # Aspiration
        '̃',   # Nasalization
    }
    result = []
    for ch in phone:
        if ch not in diacritics_to_remove and ch not in superscripts_to_remove:
            result.append(ch)
    return "".join(result)


def _merge_long_vowels(tokens: List[str]) -> List[str]:
    """Merge consecutive identical e/o vowels and e i diphthong:
       e e → e:, o o → o:, e i → e: (えい = [eː])."""
    merge_set = {"e", "o"}
    result: List[str] = []
    i = 0
    while i < len(tokens):
        # e i → e: (standard Japanese えい = [eː])
        if (
            i + 1 < len(tokens)
            and tokens[i] == "e"
            and tokens[i + 1] == "i"
        ):
            result.append("e:")
            i += 2
        elif (
            i + 1 < len(tokens)
            and tokens[i] in merge_set
            and tokens[i] == tokens[i + 1]
        ):
            result.append(f"{tokens[i]}:")
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result


def normalize_phones(phones: List[str], source: str = "auto") -> List[str]:
    """
    Normalize phone sequence for fair comparison.

    Applies normalization in order:
    1. Unicode/diacritic cleanup
    2. Multi-character IPA -> model convention mapping
    3. Palatalized consonant decomposition (ky -> k y)
    4. Gemination normalization (cl -> Q, CC -> Q C)
    5. Long vowel normalization

    Args:
        phones: List of phone symbols
        source: "model", "wikipron", or "auto" (applies all normalizations)

    Returns:
        Normalized phone list
    """
    result: List[str] = []
    i = 0

    while i < len(phones):
        phone = phones[i]

        # Skip empty tokens
        if not phone:
            i += 1
            continue

        # Step 1: Check multi-char vowel normalization first (before diacritic strip)
        if phone in VOWEL_NORMALIZE:
            normalized = VOWEL_NORMALIZE[phone]
            if normalized.endswith(":"):
                base = normalized[:-1]
                if base in ("e", "o"):
                    result.append(normalized)  # e: / o: kept as single token
                else:
                    result.append(base)
                    result.append(base)        # a: / i: / u: expanded as before
            else:
                result.append(normalized)
            i += 1
            continue

        # Step 2: Consonant normalization (multi-char IPA symbols)
        if phone in CONSONANT_NORMALIZE:
            normalized = CONSONANT_NORMALIZE[phone]
            if normalized:  # Skip empty (e.g., glottal stop)
                result.append(normalized)
            i += 1
            continue

        # Step 3: Moraic nasal normalization
        if phone in NASAL_NORMALIZE:
            result.append(NASAL_NORMALIZE[phone])
            i += 1
            continue

        # Step 3.5: Palatalization superscript decomposition (kʲ → k y)
        if 'ʲ' in phone:
            base = phone.replace('ʲ', '')
            # Apply consonant normalization to base first
            if base in CONSONANT_NORMALIZE:
                base = CONSONANT_NORMALIZE[base]
            if base:
                result.append(base)
            result.append("y")
            i += 1
            continue

        # Step 3.6: Labialization superscript decomposition (kʷ → k w)
        if 'ʷ' in phone:
            base = phone.replace('ʷ', '')
            if base in CONSONANT_NORMALIZE:
                base = CONSONANT_NORMALIZE[base]
            if base:
                result.append(base)
            result.append("w")
            i += 1
            continue

        # Step 4: Strip diacritics from remaining phones
        stripped = _strip_diacritics(phone)
        if stripped != phone and stripped in VOWEL_NORMALIZE:
            # After stripping, check vowel map again
            normalized = VOWEL_NORMALIZE[stripped]
            if normalized.endswith(":"):
                base = normalized[:-1]
                if base in ("e", "o"):
                    result.append(normalized)
                else:
                    result.append(base)
                    result.append(base)
            else:
                result.append(normalized)
            i += 1
            continue
        if stripped != phone:
            phone = stripped

        # Step 5: Palatalized consonant decomposition
        if phone in PALATALIZED_DECOMPOSE:
            result.extend(PALATALIZED_DECOMPOSE[phone])
            i += 1
            continue

        # Step 6: Labialized consonant decomposition
        if phone in LABIALIZED_DECOMPOSE:
            result.extend(LABIALIZED_DECOMPOSE[phone])
            i += 1
            continue

        # Step 7: Gemination normalization
        # 'cl' marker -> Q
        if phone == "cl":
            result.append("Q")
            i += 1
            continue

        # Doubled consonant -> Q C
        if i + 1 < len(phones) and phone == phones[i + 1]:
            if phone in GEMINATE_CONSONANTS:
                result.append("Q")
                result.append(phone)
                i += 2
                continue

        # Step 8: Long vowel with ː length mark in a single token
        if len(phone) >= 2 and phone[-1] == "ː":
            base = phone[:-1]
            if base in {"a", "i", "u", "e", "o"}:
                if base in ("e", "o"):
                    result.append(f"{base}:")
                else:
                    result.append(base)
                    result.append(base)
                i += 1
                continue

        # Step 9: IPA ɡ -> g normalization (single char)
        if phone == "ɡ":
            result.append("g")
            i += 1
            continue

        # Default: keep as-is
        result.append(phone)
        i += 1

    # Post-processing 0: Merge consecutive e e → e:, o o → o:
    result = _merge_long_vowels(result)

    # Post-processing: Remove allophonic palatalization before /i/
    # In Japanese, Cy+i → C+i because palatalization is automatic before /i/
    # WikiPron narrow IPA marks this (kʲi) but model convention doesn't (ki)
    CONSONANTS = {"k", "g", "n", "h", "b", "m", "r", "p", "d", "f", "t", "s", "z",
                  "sh", "ch", "ts", "j", "w", "N"}
    filtered = []
    j = 0
    while j < len(result):
        if (j + 2 < len(result)
                and result[j] in CONSONANTS
                and result[j + 1] == "y"
                and result[j + 2] == "i"):
            # C y i → C i (allophonic palatalization)
            filtered.append(result[j])
            # skip the 'y'
            j += 2  # next iteration picks up 'i'
        else:
            filtered.append(result[j])
            j += 1

    # Post-processing 2: Moraic nasal allophone normalization
    # WikiPron narrow IPA uses [n] before coronals and [m] before labials
    # for the moraic nasal ん, but model convention uses N for all allophones.
    CORONAL = {"t", "d", "n", "s", "z", "ts", "ch", "j", "sh", "r", "ry"}
    LABIAL = {"p", "b", "m", "my", "by", "py"}
    result2 = []
    k = 0
    while k < len(filtered):
        if (k + 1 < len(filtered)
                and filtered[k] == "n"
                and filtered[k + 1] in CORONAL):
            result2.append("N")
        elif (k + 1 < len(filtered)
                and filtered[k] == "m"
                and filtered[k + 1] in LABIAL):
            result2.append("N")
        else:
            result2.append(filtered[k])
        k += 1

    return result2


def normalize_phones_list(phones_list: List[List[str]]) -> List[List[str]]:
    """Normalize a list of phone sequences."""
    return [normalize_phones(phones) for phones in phones_list]


def phones_to_normalized_string(phones_str: str) -> str:
    """Convert space-separated phones to normalized form."""
    phones = phones_str.split()
    normalized = normalize_phones(phones)
    return " ".join(normalized)


def compute_normalized_per(ref_phones: List[List[str]], hyp_phones: List[List[str]]) -> tuple:
    """
    Compute PER with normalization applied to both sides.

    Returns:
        (per, edit_distance, ref_length)
    """
    total_dist = 0
    total_len = 0

    for ref, hyp in zip(ref_phones, hyp_phones):
        ref_norm = normalize_phones(ref)
        hyp_norm = normalize_phones(hyp)

        dist = levenshtein(ref_norm, hyp_norm)
        total_dist += dist
        total_len += len(ref_norm)

    per = total_dist / total_len if total_len > 0 else 0.0
    return per, total_dist, total_len


def levenshtein(s1: List[str], s2: List[str]) -> int:
    """Compute Levenshtein distance between two sequences."""
    if len(s1) < len(s2):
        return levenshtein(s2, s1)

    if len(s2) == 0:
        return len(s1)

    prev_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            cost = 0 if c1 == c2 else 1
            curr_row.append(min(
                curr_row[j] + 1,      # insertion
                prev_row[j + 1] + 1,  # deletion
                prev_row[j] + cost    # substitution
            ))
        prev_row = curr_row

    return prev_row[-1]


if __name__ == "__main__":
    # Test cases demonstrating normalization
    test_cases = [
        ("cl k a", "k k a"),          # gemination
        ("a a", "a a"),                # long vowel (already same)
        ("ky o", "k y o"),             # palatalization
        ("ry u u", "r y u u"),         # ry decomposition
        ("sh i N", "ɕ i ɴ"),          # consonant + nasal normalization
        ("ch a", "tɕ a"),              # affricate normalization
        ("ky o", "kʲ o"),             # palatalization superscript (kʲ → k y)
        ("k i", "kʲ i"),              # allophonic palatalization before /i/ (kʲi → ki)
        ("r i", "ɾʲ i"),              # ɾʲi → ri (allophonic before /i/)
        ("w a", "ɰ a"),               # ɰ → w
        ("N a", "ɰ̃ a"),               # ɰ̃ → N (moraic nasal)
        ("N", "ŋ"),                    # ŋ → N
        ("k w a", "kʷ a"),            # labialization superscript (kʷ → k w)
        ("N t a", "n t a"),             # moraic nasal allophone [n] before coronal
        ("N b a", "m b a"),             # moraic nasal allophone [m] before labial
        ("n a", "n a"),                 # regular n before vowel (な行) stays n
        ("m a", "m a"),                 # regular m before vowel (ま行) stays m
    ]

    for model, wp in test_cases:
        m_norm = phones_to_normalized_string(model)
        w_norm = phones_to_normalized_string(wp)
        print(f"Model: {model:20s} -> {m_norm}")
        print(f"WikiP: {wp:20s} -> {w_norm}")
        match = "MATCH" if m_norm == w_norm else "DIFF"
        print(f"  [{match}]")
        print()
