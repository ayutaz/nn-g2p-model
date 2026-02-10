#!/usr/bin/env python3
"""Extract unique Japanese words from Wikipedia for pseudo-labeling.

Downloads Japanese Wikipedia via HuggingFace datasets, extracts unique
words (morphemes) using pyopenjtalk, and saves as a plain text file
(one word per line) for use with generate_pseudo_labels.py.

Usage:
    python scripts/data/extract_wiki_words.py \
        --output data/pretrain/ja_wiki_words.txt \
        --max-words 200000 \
        --exclude-tsv data/train/ja_train_300k.tsv
"""
import argparse
import csv
import os
import re
import sys
from typing import Set

JAPANESE_RE = re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF\u3005ー]+")
HIRAGANA_ONLY_RE = re.compile(r"^[\u3040-\u309F]+$")
KATAKANA_ONLY_RE = re.compile(r"^[\u30A0-\u30FF]+$")


def load_existing_words(tsv_paths: list[str]) -> Set[str]:
    """Load existing words from TSV files to exclude from output."""
    words = set()
    for path in tsv_paths:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                words.add(row["grapheme"].strip())
    return words


def extract_words_from_text(text: str) -> list[str]:
    """Extract Japanese word-like tokens from text using regex."""
    return JAPANESE_RE.findall(text)


def is_valid_word(word: str, min_len: int = 2, max_len: int = 20) -> bool:
    """Check if a word is valid for pseudo-labeling."""
    if len(word) < min_len or len(word) > max_len:
        return False
    # Skip single hiragana particles
    if len(word) <= 1:
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract Wikipedia words for pseudo-labeling")
    ap.add_argument("--output", required=True, help="Output text file (one word per line)")
    ap.add_argument("--max-words", type=int, default=200000, help="Maximum unique words")
    ap.add_argument("--max-articles", type=int, default=0, help="Max articles to process (0=auto)")
    ap.add_argument("--min-len", type=int, default=2, help="Minimum word length in chars")
    ap.add_argument("--max-len", type=int, default=20, help="Maximum word length in chars")
    ap.add_argument("--exclude-tsv", nargs="*", default=[], help="TSV files with words to exclude")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import random
    rng = random.Random(args.seed)

    # Load existing words to exclude
    exclude = set()
    if args.exclude_tsv:
        print(f"Loading existing words from {len(args.exclude_tsv)} TSV files...")
        exclude = load_existing_words(args.exclude_tsv)
        print(f"  Loaded {len(exclude):,} existing words to exclude")

    # Load Wikipedia
    print("Loading Japanese Wikipedia...")
    try:
        from datasets import load_dataset
    except ImportError:
        print("Error: datasets library required. Install with: pip install datasets")
        sys.exit(1)

    dataset_sources = [
        ("hpprc/wikipedia-ja", None, "train"),
        ("izumi-lab/wikipedia-ja-20230720", None, "train"),
    ]

    dataset = None
    for repo, config, split in dataset_sources:
        try:
            print(f"  Trying: {repo}...")
            dataset = load_dataset(repo, config, split=split, streaming=True)
            print(f"  Loaded: {repo}")
            break
        except Exception as e:
            print(f"  Failed: {e}")

    if dataset is None:
        print("Error: Could not load Wikipedia dataset")
        sys.exit(1)

    # Extract unique words
    unique_words: Set[str] = set()
    article_count = 0

    for article in dataset:
        text = article.get("text") or article.get("passage") or article.get("content", "")
        if not text:
            continue

        words = extract_words_from_text(text)
        for w in words:
            if not is_valid_word(w, args.min_len, args.max_len):
                continue
            if w in exclude:
                continue
            unique_words.add(w)

        article_count += 1
        if article_count % 10000 == 0:
            print(f"  Articles: {article_count:,}, Unique words: {len(unique_words):,}")

        if len(unique_words) >= args.max_words * 2:
            # Collect 2x target for variety
            break

        if args.max_articles and article_count >= args.max_articles:
            break

    print(f"Collected {len(unique_words):,} unique words from {article_count:,} articles")

    # Sample to target size and shuffle
    word_list = list(unique_words)
    rng.shuffle(word_list)
    if len(word_list) > args.max_words:
        word_list = word_list[:args.max_words]

    # Write output
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for w in word_list:
            f.write(w + "\n")

    print(f"Wrote {len(word_list):,} words to {args.output}")


if __name__ == "__main__":
    main()
