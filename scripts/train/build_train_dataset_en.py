#!/usr/bin/env python3
import argparse
import csv
import os
import random
import re
import urllib.request
from typing import Dict, Iterable, List, Set, Tuple

from wordfreq import top_n_list


WORD_RE = re.compile(r"^[A-Z]+$")
WORD_APOS_RE = re.compile(r"^[A-Z']+$")


def _load_mapping(path: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            mapping[parts[0].upper()] = parts[1]
    return mapping


def _download_lines(url: str) -> List[str]:
    with urllib.request.urlopen(url) as resp:
        data = resp.read()
    return data.decode("latin-1").splitlines()


def _load_arpabet_dict(lines: Iterable[str], allow_apostrophe: bool) -> Dict[str, List[str]]:
    entries: Dict[str, List[str]] = {}
    word_re = WORD_APOS_RE if allow_apostrophe else WORD_RE
    for line in lines:
        line = line.strip()
        if not line or line.startswith(";;;") or line.startswith("#"):
            continue
        if " #" in line:
            line = re.sub(r"\s+#.*$", "", line)
        parts = line.split()
        if len(parts) < 2:
            continue
        word = parts[0]
        phones = parts[1:]
        base = re.sub(r"\(\d+\)$", "", word).upper()
        if not word_re.match(base):
            continue
        if base in entries:
            continue
        entries[base] = phones
    return entries


def _arpabet_to_ipa_and_stress(
    phones: List[str], mapping: Dict[str, str]
) -> Tuple[List[str], List[str]] | Tuple[None, None]:
    ipa_tokens: List[str] = []
    stress_tokens: List[str] = []
    for phone in phones:
        phone = phone.upper()
        stress_digit = None
        key = phone
        match = re.match(r"^([A-Z]+)([012])$", phone)
        if match:
            base = match.group(1)
            stress_digit = match.group(2)
            if phone not in mapping:
                key = base
        if key not in mapping:
            return None, None
        ipa_tokens.append(mapping[key])
        if stress_digit is not None:
            stress_tokens.append(stress_digit)
    return ipa_tokens, stress_tokens


def _read_eval_vocab(paths: List[str]) -> Set[str]:
    vocab: Set[str] = set()
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                vocab.add(row["grapheme"].upper())
    return vocab


def _iter_by_frequency(
    cmu: Dict[str, List[str]],
    mfa: Dict[str, List[str]],
    allow_apostrophe: bool,
    top_n: int,
    seed: int,
) -> List[str]:
    word_re = WORD_APOS_RE if allow_apostrophe else WORD_RE
    seen: Set[str] = set()
    ordered: List[str] = []
    for word in top_n_list("en", top_n):
        up = word.upper()
        if not word_re.match(up):
            continue
        if up not in cmu and up not in mfa:
            continue
        if up in seen:
            continue
        seen.add(up)
        ordered.append(up)

    # fallback: add remaining words randomly
    remaining = [w for w in set(cmu) | set(mfa) if w not in seen]
    rng = random.Random(seed)
    rng.shuffle(remaining)
    ordered.extend(remaining)
    return ordered


def _write_tsv(path: str, rows: Iterable[Tuple[str, str, str, str, str]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["lang", "grapheme", "phones", "prosody_or_stress", "is_oov"])
        for row in rows:
            writer.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build EN training dataset TSV")
    ap.add_argument("--out", default="data/train/en_train.tsv", help="Output TSV")
    ap.add_argument(
        "--cmudict-url",
        default="https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict",
        help="CMUdict raw URL",
    )
    ap.add_argument(
        "--mfa-url",
        default="https://raw.githubusercontent.com/MontrealCorpusTools/mfa-models/main/dictionary/english/us_arpa/english_us_arpa.dict",
        help="MFA English US ARPA dictionary URL",
    )
    ap.add_argument(
        "--mapping",
        default="configs/arpabet_to_ipa.tsv",
        help="ARPAbet to IPA mapping TSV",
    )
    ap.add_argument("--top-n", type=int, default=200000, help="Wordfreq top N")
    ap.add_argument("--max-words", type=int, default=0, help="Max total words (0=all)")
    ap.add_argument("--seed", type=int, default=13, help="Random seed")
    ap.add_argument(
        "--allow-apostrophe",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow apostrophes in words (default: false)",
    )
    ap.add_argument(
        "--exclude-eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude words present in eval TSVs (default: true)",
    )
    ap.add_argument(
        "--eval-files",
        nargs="*",
        default=["data/eval/en_dev.tsv", "data/eval/en_test.tsv"],
        help="Eval TSVs to exclude when --exclude-eval is true",
    )
    args = ap.parse_args()

    mapping = _load_mapping(args.mapping)
    cmu = _load_arpabet_dict(_download_lines(args.cmudict_url), args.allow_apostrophe)
    mfa = _load_arpabet_dict(_download_lines(args.mfa_url), args.allow_apostrophe)

    exclude = _read_eval_vocab(args.eval_files) if args.exclude_eval else set()

    ordered = _iter_by_frequency(cmu, mfa, args.allow_apostrophe, args.top_n, args.seed)

    rows: List[Tuple[str, str, str, str, str]] = []
    for word in ordered:
        if word in exclude:
            continue
        source = "0" if word in cmu else "1"
        phones = cmu.get(word) or mfa.get(word)
        if not phones:
            continue
        ipa_tokens, stress_tokens = _arpabet_to_ipa_and_stress(phones, mapping)
        if ipa_tokens is None:
            continue
        rows.append(
            (
                "en",
                word,
                " ".join(ipa_tokens),
                " ".join(stress_tokens),
                source,
            )
        )
        if args.max_words and len(rows) >= args.max_words:
            break

    _write_tsv(args.out, rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
