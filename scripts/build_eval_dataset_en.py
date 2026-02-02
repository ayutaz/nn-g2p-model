#!/usr/bin/env python
import argparse
import csv
import os
import random
import re
import urllib.request
from typing import Dict, Iterable, List, Tuple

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


def _download_cmudict(url: str) -> List[str]:
    with urllib.request.urlopen(url) as resp:
        data = resp.read()
    return data.decode("latin-1").splitlines()


def _load_arpabet_dict(
    lines: Iterable[str], allow_apostrophe: bool
) -> Dict[str, List[str]]:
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


def _iter_candidates(
    cmudict: Dict[str, List[str]],
    wordlist_path: str | None,
    top_n: int,
    allow_apostrophe: bool,
    seed: int,
) -> List[str]:
    word_re = WORD_APOS_RE if allow_apostrophe else WORD_RE
    if wordlist_path:
        with open(wordlist_path, "r", encoding="utf-8") as f:
            candidates = [line.strip() for line in f if line.strip()]
    else:
        candidates = top_n_list("en", top_n)
    rng = random.Random(seed)
    rng.shuffle(candidates)
    out: List[str] = []
    seen: set[str] = set()
    for word in candidates:
        up = word.upper()
        if not word_re.match(up):
            continue
        if up not in cmudict:
            continue
        if up in seen:
            continue
        seen.add(up)
        out.append(up)
    return out


def _write_tsv(path: str, rows: Iterable[Tuple[str, str, str, str, str]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["lang", "grapheme", "phones", "prosody_or_stress", "is_oov"])
        for row in rows:
            writer.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build EN eval dataset (CMUdict + ARPAbet->IPA)"
    )
    ap.add_argument("--out-dir", default="data/eval", help="Output directory")
    ap.add_argument(
        "--cmudict-url",
        default="https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict",
        help="CMUdict raw URL",
    )
    ap.add_argument(
        "--mfa-url",
        default="https://raw.githubusercontent.com/MontrealCorpusTools/mfa-models/main/dictionary/english/us_arpa/english_us_arpa.dict",
        help="MFA English US ARPA dictionary URL (for true OOV)",
    )
    ap.add_argument(
        "--mapping",
        default="configs/arpabet_to_ipa.tsv",
        help="ARPAbet to IPA mapping TSV",
    )
    ap.add_argument("--wordlist", default="", help="Optional wordlist path")
    ap.add_argument("--top-n", type=int, default=200000, help="Top N wordfreq list")
    ap.add_argument("--known-size", type=int, default=5000, help="Known word count")
    ap.add_argument("--oov-size", type=int, default=1000, help="OOV word count")
    ap.add_argument("--dev-ratio", type=float, default=0.2, help="Dev split ratio")
    ap.add_argument("--seed", type=int, default=13, help="Random seed")
    ap.add_argument(
        "--oov-source",
        choices=["holdout", "mfa_us_arpa"],
        default="holdout",
        help="OOV source: holdout from CMUdict or MFA English US ARPA dictionary",
    )
    ap.add_argument(
        "--allow-apostrophe",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow apostrophes in words (default: false)",
    )
    args = ap.parse_args()

    mapping = _load_mapping(args.mapping)
    lines = _download_cmudict(args.cmudict_url)
    cmudict = _load_arpabet_dict(lines, args.allow_apostrophe)

    candidates = _iter_candidates(
        cmudict,
        args.wordlist or None,
        args.top_n,
        args.allow_apostrophe,
        args.seed,
    )

    rng = random.Random(args.seed)
    rng.shuffle(candidates)

    known_entries: List[Tuple[str, str, str]] = []
    known_word_set: set[str] = set()
    for word in candidates:
        phones = cmudict[word]
        ipa_tokens, stress_tokens = _arpabet_to_ipa_and_stress(phones, mapping)
        if ipa_tokens is None or not stress_tokens:
            continue
        known_entries.append((word, " ".join(ipa_tokens), " ".join(stress_tokens)))
        known_word_set.add(word)
        if len(known_entries) >= args.known_size:
            break

    if len(known_entries) < args.known_size:
        # fall back to CMUdict random order if wordfreq list is insufficient
        fallback = list(cmudict.keys())
        rng.shuffle(fallback)
        for word in fallback:
            if word in known_word_set:
                continue
            phones = cmudict[word]
            ipa_tokens, stress_tokens = _arpabet_to_ipa_and_stress(phones, mapping)
            if ipa_tokens is None or not stress_tokens:
                continue
            known_entries.append((word, " ".join(ipa_tokens), " ".join(stress_tokens)))
            known_word_set.add(word)
            if len(known_entries) >= args.known_size:
                break

    if len(known_entries) < args.known_size:
        raise SystemExit(
            f"Insufficient known samples: {len(known_entries)}/{args.known_size}. "
            "Try increasing --top-n or relaxing filters."
        )

    oov_entries: List[Tuple[str, str, str]] = []
    if args.oov_source == "holdout":
        # OOV as CMUdict hold-out (fast baseline)
        remaining = [w for w in cmudict.keys() if w not in known_word_set]
        rng.shuffle(remaining)
        oov_word_set: set[str] = set()
        for word in remaining:
            phones = cmudict[word]
            ipa_tokens, stress_tokens = _arpabet_to_ipa_and_stress(phones, mapping)
            if ipa_tokens is None or not stress_tokens:
                continue
            oov_entries.append((word, " ".join(ipa_tokens), " ".join(stress_tokens)))
            oov_word_set.add(word)
            if len(oov_entries) >= args.oov_size:
                break
    else:
        # OOV from MFA English US ARPA dictionary (true dictionary-external vs CMUdict)
        mfa_lines = _download_cmudict(args.mfa_url)
        mfa_dict = _load_arpabet_dict(mfa_lines, args.allow_apostrophe)
        # prioritize by wordfreq list
        candidate_oov = []
        word_re = WORD_APOS_RE if args.allow_apostrophe else WORD_RE
        for w in top_n_list("en", args.top_n):
            up = w.upper()
            if not word_re.match(up):
                continue
            if up in cmudict:
                continue
            if up not in mfa_dict:
                continue
            candidate_oov.append(up)
        oov_word_set = set()
        for word in candidate_oov:
            phones = mfa_dict[word]
            ipa_tokens, stress_tokens = _arpabet_to_ipa_and_stress(phones, mapping)
            if ipa_tokens is None or not stress_tokens:
                continue
            oov_entries.append((word, " ".join(ipa_tokens), " ".join(stress_tokens)))
            oov_word_set.add(word)
            if len(oov_entries) >= args.oov_size:
                break
        if len(oov_entries) < args.oov_size:
            # fallback to random MFA-only entries
            remaining = [w for w in mfa_dict.keys() if w not in cmudict]
            rng.shuffle(remaining)
            for word in remaining:
                if word in oov_word_set:
                    continue
                phones = mfa_dict[word]
                ipa_tokens, stress_tokens = _arpabet_to_ipa_and_stress(phones, mapping)
                if ipa_tokens is None or not stress_tokens:
                    continue
                oov_entries.append((word, " ".join(ipa_tokens), " ".join(stress_tokens)))
                oov_word_set.add(word)
                if len(oov_entries) >= args.oov_size:
                    break

    if len(oov_entries) < args.oov_size:
        raise SystemExit(
            f"Insufficient OOV samples: {len(oov_entries)}/{args.oov_size}. "
            "Try increasing --top-n or relaxing filters."
        )

    rng.shuffle(known_entries)
    rng.shuffle(oov_entries)

    dev_known = int(args.known_size * args.dev_ratio)
    dev_oov = int(args.oov_size * args.dev_ratio)

    known_dev = known_entries[:dev_known]
    known_test = known_entries[dev_known:args.known_size]
    oov_dev = oov_entries[:dev_oov]
    oov_test = oov_entries[dev_oov:args.oov_size]

    dev_rows = [("en", w, p, s, "0") for (w, p, s) in known_dev] + [
        ("en", w, p, s, "1") for (w, p, s) in oov_dev
    ]
    test_rows = [("en", w, p, s, "0") for (w, p, s) in known_test] + [
        ("en", w, p, s, "1") for (w, p, s) in oov_test
    ]

    rng.shuffle(dev_rows)
    rng.shuffle(test_rows)

    _write_tsv(os.path.join(args.out_dir, "en_dev.tsv"), dev_rows)
    _write_tsv(os.path.join(args.out_dir, "en_test.tsv"), test_rows)

    print(
        f"Wrote en_dev.tsv ({len(dev_rows)}) and en_test.tsv ({len(test_rows)}) to {args.out_dir}"
    )


if __name__ == "__main__":
    main()
