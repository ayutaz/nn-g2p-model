#!/usr/bin/env python
import argparse
import csv
import os
import random
import re
import sys
from typing import Iterable, List, Tuple

from sudachipy import dictionary
from sudachipy import tokenizer as sudachi_tokenizer
from wordfreq import top_n_list

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)

from jp_prosody import PROSODY_SYMBOLS, pyopenjtalk_g2p_prosody


JAPANESE_RE = re.compile(r"^[\u3040-\u30FF\u4E00-\u9FFF\u3005ー]+$")


def _is_japanese_word(word: str, min_len: int, max_len: int) -> bool:
    if not word:
        return False
    if len(word) < min_len or len(word) > max_len:
        return False
    if "・" in word:
        return False
    return JAPANESE_RE.match(word) is not None


def _iter_candidates(wordlist_path: str | None, top_n: int) -> List[str]:
    if wordlist_path:
        with open(wordlist_path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    return list(top_n_list("ja", top_n))


def _classify_word(tokenizer_obj, mode, word: str, allow_multi_oov: bool) -> str | None:
    morphemes = tokenizer_obj.tokenize(word, mode)
    if len(morphemes) != 1:
        if not allow_multi_oov:
            return None
        surface = "".join(m.surface() for m in morphemes)
        if surface != word:
            return None
        return "oov"
    morpheme = morphemes[0]
    if morpheme.surface() != word:
        return None
    return "oov" if morpheme.is_oov() else "known"


def _make_entry(word: str, require_marine: bool) -> Tuple[str, str, str] | None:
    if require_marine:
        try:
            pyopenjtalk_g2p_prosody(word, run_marine=True)
        except Exception:
            return None
    try:
        prosody = pyopenjtalk_g2p_prosody(word)
    except Exception:
        return None
    phones = [t for t in prosody if t not in PROSODY_SYMBOLS]
    if not phones:
        return None
    return word, " ".join(phones), " ".join(prosody)


def _write_tsv(path: str, rows: Iterable[Tuple[str, str, str, str, str]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["lang", "grapheme", "phones", "prosody_or_stress", "is_oov"])
        for row in rows:
            writer.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build JA eval dataset with prosody")
    ap.add_argument("--out-dir", default="data/eval", help="Output directory")
    ap.add_argument("--wordlist", default="", help="Optional wordlist path")
    ap.add_argument("--top-n", type=int, default=200000, help="Top N list from wordfreq")
    ap.add_argument("--known-size", type=int, default=5000, help="Known word count")
    ap.add_argument("--oov-size", type=int, default=1000, help="OOV word count")
    ap.add_argument("--dev-ratio", type=float, default=0.2, help="Dev split ratio")
    ap.add_argument("--seed", type=int, default=13, help="Random seed")
    ap.add_argument("--min-length", type=int, default=1, help="Min length (chars)")
    ap.add_argument("--max-length", type=int, default=20, help="Max length (chars)")
    ap.add_argument(
        "--allow-multi-token-oov",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Treat multi-token words as OOV (default: true)",
    )
    ap.add_argument(
        "--require-marine",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Only keep samples that succeed with marine (default: false)",
    )
    args = ap.parse_args()

    wordlist_path = args.wordlist or None
    rng = random.Random(args.seed)

    candidates = _iter_candidates(wordlist_path, args.top_n)
    rng.shuffle(candidates)

    tokenizer_obj = dictionary.Dictionary().create()
    mode = sudachi_tokenizer.Tokenizer.SplitMode.C

    known_entries: List[Tuple[str, str, str]] = []
    oov_entries: List[Tuple[str, str, str]] = []
    seen: set[str] = set()

    for word in candidates:
        if word in seen:
            continue
        seen.add(word)
        if not _is_japanese_word(word, args.min_length, args.max_length):
            continue
        cls = _classify_word(tokenizer_obj, mode, word, args.allow_multi_token_oov)
        if cls is None:
            continue
        entry = _make_entry(word, args.require_marine)
        if entry is None:
            continue
        if cls == "known" and len(known_entries) < args.known_size:
            known_entries.append(entry)
        elif cls == "oov" and len(oov_entries) < args.oov_size:
            oov_entries.append(entry)

        if len(known_entries) >= args.known_size and len(oov_entries) >= args.oov_size:
            break

    if len(known_entries) < args.known_size or len(oov_entries) < args.oov_size:
        raise SystemExit(
            f"Insufficient samples: known={len(known_entries)}/{args.known_size}, "
            f"oov={len(oov_entries)}/{args.oov_size}. "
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

    dev_rows = [("ja", w, p, pr, "0") for (w, p, pr) in known_dev] + [
        ("ja", w, p, pr, "1") for (w, p, pr) in oov_dev
    ]
    test_rows = [("ja", w, p, pr, "0") for (w, p, pr) in known_test] + [
        ("ja", w, p, pr, "1") for (w, p, pr) in oov_test
    ]

    rng.shuffle(dev_rows)
    rng.shuffle(test_rows)

    _write_tsv(os.path.join(args.out_dir, "ja_dev.tsv"), dev_rows)
    _write_tsv(os.path.join(args.out_dir, "ja_test.tsv"), test_rows)

    print(
        f"Wrote ja_dev.tsv ({len(dev_rows)}) and ja_test.tsv ({len(test_rows)}) to {args.out_dir}"
    )


if __name__ == "__main__":
    main()
