#!/usr/bin/env python3
import argparse
import csv
import os
import random
import re
import sys
from multiprocessing import Pool
from typing import Iterable, List, Set, Tuple

from sudachipy import dictionary
from sudachipy import tokenizer as sudachi_tokenizer
from wordfreq import top_n_list

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(SCRIPT_DIR, ".."))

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


def _make_entry(word: str, run_marine: bool) -> Tuple[str, str, str] | None:
    try:
        prosody = pyopenjtalk_g2p_prosody(word, run_marine=run_marine)
    except Exception:
        return None
    phones = [t for t in prosody if t not in PROSODY_SYMBOLS]
    if not phones:
        return None
    return word, " ".join(phones), " ".join(prosody)


def _make_entry_wrapper(args: Tuple[str, str, bool]) -> Tuple[str, str, str, str] | None:
    """Wrapper for multiprocessing: (word, cls, run_marine) -> row or None."""
    word, cls, run_marine = args
    entry = _make_entry(word, run_marine)
    if entry is None:
        return None
    word, phones, prosody = entry
    return ("ja", word, phones, prosody, "1" if cls == "oov" else "0")


def _read_eval_vocab(paths: List[str]) -> Set[str]:
    vocab: Set[str] = set()
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                vocab.add(row["grapheme"])
    return vocab


def _write_tsv(path: str, rows: Iterable[Tuple[str, str, str, str, str]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["lang", "grapheme", "phones", "prosody_or_stress", "is_oov"])
        for row in rows:
            writer.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build JA training dataset TSV")
    ap.add_argument("--out", default="data/train/ja_train.tsv", help="Output TSV")
    ap.add_argument("--wordlist", default="", help="Optional wordlist path")
    ap.add_argument("--top-n", type=int, default=300000, help="Top N list from wordfreq")
    ap.add_argument("--max-words", type=int, default=0, help="Max total words (0=all)")
    ap.add_argument("--seed", type=int, default=13, help="Random seed")
    ap.add_argument("--min-length", type=int, default=1, help="Min length (chars)")
    ap.add_argument("--max-length", type=int, default=20, help="Max length (chars)")
    ap.add_argument("--workers", type=int, default=80,
                    help="Parallel workers for G2P (default: 80)")
    ap.add_argument(
        "--allow-multi-token-oov",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Treat multi-token words as OOV (default: true)",
    )
    ap.add_argument(
        "--run-marine",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use marine in pyopenjtalk for prosody labels (default: false)",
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
        default=["data/eval/ja_dev.tsv", "data/eval/ja_test.tsv"],
        help="Eval TSVs to exclude when --exclude-eval is true",
    )
    args = ap.parse_args()

    rng = random.Random(args.seed)
    candidates = _iter_candidates(args.wordlist or None, args.top_n)
    rng.shuffle(candidates)

    tokenizer_obj = dictionary.Dictionary().create()
    mode = sudachi_tokenizer.Tokenizer.SplitMode.C

    exclude = _read_eval_vocab(args.eval_files) if args.exclude_eval else set()

    # Phase 1: fast filtering with Sudachi (single process)
    filtered: List[Tuple[str, str]] = []  # (word, cls)
    seen: Set[str] = set()
    for word in candidates:
        if word in seen or word in exclude:
            continue
        seen.add(word)
        if not _is_japanese_word(word, args.min_length, args.max_length):
            continue
        cls = _classify_word(tokenizer_obj, mode, word, args.allow_multi_token_oov)
        if cls is None:
            continue
        filtered.append((word, cls))
        # Over-collect to account for G2P failures
        if args.max_words and len(filtered) >= args.max_words * 2:
            break

    print(f"Filtered {len(filtered)} candidates, running G2P with multiprocessing...")

    # Phase 2: parallel G2P conversion
    num_workers = args.workers
    work_items = [(word, cls, args.run_marine) for word, cls in filtered]

    rows: List[Tuple[str, str, str, str, str]] = []
    with Pool(processes=num_workers) as pool:
        for result in pool.imap(_make_entry_wrapper, work_items, chunksize=64):
            if result is not None:
                rows.append(result)
                if args.max_words and len(rows) >= args.max_words:
                    break

    _write_tsv(args.out, rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
