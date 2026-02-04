#!/usr/bin/env python3
"""Build sentence-level Japanese G2P training dataset.

Fetches sentences from Wikipedia (via Hugging Face datasets) or Aozora Bunko,
processes them with pyopenjtalk to generate phonemes and prosody labels.

Usage:
    # From Wikipedia (default)
    python scripts/train/build_sentence_dataset_ja.py \
        --source wikipedia \
        --max-sentences 500000 \
        --output data/train/ja_sentence_train.tsv

    # From Aozora Bunko
    python scripts/train/build_sentence_dataset_ja.py \
        --source aozora \
        --max-sentences 100000 \
        --output data/train/ja_sentence_train.tsv
"""
import argparse
import csv
import os
import random
import re
import sys
from multiprocessing import Pool
from typing import Generator, List, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(SCRIPT_DIR, ".."))

from jp_prosody import PROSODY_SYMBOLS, pyopenjtalk_g2p_prosody

# Regex patterns
JAPANESE_RE = re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF\u3005ー]")
SENTENCE_SPLIT_RE = re.compile(r"[。！？!?]+")
CLEAN_RE = re.compile(r"[^\u3040-\u30FF\u4E00-\u9FFF\u3005ー、，,\s]")
WHITESPACE_RE = re.compile(r"\s+")


def _clean_sentence(text: str) -> str:
    """Clean and normalize a sentence."""
    # Remove non-Japanese characters except punctuation
    text = CLEAN_RE.sub("", text)
    # Normalize whitespace
    text = WHITESPACE_RE.sub("", text)
    return text.strip()


def _is_valid_sentence(text: str, min_len: int, max_len: int) -> bool:
    """Check if sentence is valid for training."""
    if not text:
        return False
    length = len(text)
    if length < min_len or length > max_len:
        return False
    # Must contain at least one Japanese character
    if not JAPANESE_RE.search(text):
        return False
    return True


def _split_into_sentences(text: str) -> List[str]:
    """Split text into sentences by Japanese punctuation."""
    # Split by sentence-ending punctuation
    parts = SENTENCE_SPLIT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def _iter_wikipedia_sentences(
    max_articles: int = 0,
    streaming: bool = True,
) -> Generator[str, None, None]:
    """Iterate over sentences from Japanese Wikipedia."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "datasets library required. Install with: pip install datasets"
        )

    # Load Japanese Wikipedia from Hugging Face
    # Using a maintained Japanese Wikipedia dataset (Parquet format)
    # Try multiple dataset sources in order of preference
    dataset_sources = [
        ("hpprc/wikipedia-ja", None, "train"),
        ("izumi-lab/wikipedia-ja-20230720", None, "train"),
        ("singletongue/wikipedia-utils", "passages-c400-jawiki-20230403", "train"),
    ]

    dataset = None
    for repo, config, split in dataset_sources:
        try:
            print(f"  Trying dataset: {repo} (config={config})...")
            if config:
                dataset = load_dataset(repo, config, split=split, streaming=streaming)
            else:
                dataset = load_dataset(repo, split=split, streaming=streaming)
            print(f"  Successfully loaded: {repo}")
            break
        except Exception as e:
            print(f"  Failed to load {repo}: {e}")
            continue

    if dataset is None:
        raise RuntimeError(
            "Could not load any Japanese Wikipedia dataset. "
            "Please check your internet connection or use --source aozora."
        )

    article_count = 0
    for article in dataset:
        # Handle different column names across datasets
        text = article.get("text") or article.get("passage") or article.get("content", "")
        if not text:
            continue

        # Split into sentences
        for sentence in _split_into_sentences(text):
            yield sentence

        article_count += 1
        if max_articles and article_count >= max_articles:
            break


def _iter_aozora_sentences(
    data_path: str = "",
    max_files: int = 0,
) -> Generator[str, None, None]:
    """Iterate over sentences from Aozora Bunko corpus."""
    if not data_path:
        # Default path for aozora corpus
        data_path = "data/aozora"

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Aozora corpus not found at {data_path}. "
            "Download from: https://github.com/ryancahildebrandt/aozora_corpus"
        )

    file_count = 0
    for root, _, files in os.walk(data_path):
        for fname in files:
            if not fname.endswith(".txt"):
                continue

            fpath = os.path.join(root, fname)
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
            except Exception:
                continue

            for sentence in _split_into_sentences(text):
                yield sentence

            file_count += 1
            if max_files and file_count >= max_files:
                return


def _process_sentence(args: Tuple[str, bool]) -> Tuple[str, str, str, int] | None:
    """Process a sentence to extract phones and prosody.

    Args:
        args: (sentence, run_marine) tuple

    Returns:
        (sentence, phones, prosody, morpheme_count) or None if processing fails
    """
    sentence, run_marine = args

    try:
        # Get prosody with phonemes
        prosody_list = pyopenjtalk_g2p_prosody(sentence, run_marine=run_marine)

        if not prosody_list:
            return None

        # Separate phones and prosody
        phones = [t for t in prosody_list if t not in PROSODY_SYMBOLS]
        if not phones:
            return None

        phones_str = " ".join(phones)
        prosody_str = " ".join(prosody_list)

        # Count morphemes using pause markers as approximate boundary
        # Morpheme count is approximate based on prosody phrase boundaries
        morpheme_count = prosody_str.count("#") + prosody_str.count("_") + 1

        return (sentence, phones_str, prosody_str, morpheme_count)

    except Exception:
        return None


def _write_tsv(
    path: str,
    rows: List[Tuple[str, str, str, str, str]],
) -> None:
    """Write rows to TSV file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["lang", "grapheme", "phones", "prosody_or_stress", "is_oov"])
        for row in rows:
            writer.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build sentence-level Japanese G2P training dataset"
    )
    ap.add_argument(
        "--source",
        choices=["wikipedia", "aozora"],
        default="wikipedia",
        help="Data source (default: wikipedia)",
    )
    ap.add_argument(
        "--output",
        default="data/train/ja_sentence_train.tsv",
        help="Output TSV path",
    )
    ap.add_argument(
        "--max-sentences",
        type=int,
        default=500000,
        help="Maximum number of sentences to collect (default: 500000)",
    )
    ap.add_argument(
        "--max-articles",
        type=int,
        default=0,
        help="Maximum Wikipedia articles to process (0=unlimited)",
    )
    ap.add_argument(
        "--aozora-path",
        default="",
        help="Path to Aozora corpus directory",
    )
    ap.add_argument(
        "--min-length",
        type=int,
        default=5,
        help="Minimum sentence length in characters (default: 5)",
    )
    ap.add_argument(
        "--max-length",
        type=int,
        default=100,
        help="Maximum sentence length in characters (default: 100)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=80,
        help="Number of parallel workers for G2P processing (default: 80)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=13,
        help="Random seed for shuffling (default: 13)",
    )
    ap.add_argument(
        "--run-marine",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use marine for prosody labels (default: false)",
    )
    ap.add_argument(
        "--dev-split",
        type=float,
        default=0.0,
        help="Fraction to split for dev set (default: 0.0, no split)",
    )
    ap.add_argument(
        "--dev-output",
        default="data/eval/ja_sentence_dev.tsv",
        help="Dev set output path (if --dev-split > 0)",
    )
    args = ap.parse_args()

    rng = random.Random(args.seed)

    # Collect sentences from source
    print(f"Collecting sentences from {args.source}...")

    if args.source == "wikipedia":
        sentence_iter = _iter_wikipedia_sentences(
            max_articles=args.max_articles,
            streaming=True,
        )
    else:
        sentence_iter = _iter_aozora_sentences(
            data_path=args.aozora_path,
            max_files=args.max_articles if args.max_articles else 0,
        )

    # Filter and collect unique sentences
    seen: set[str] = set()
    candidates: List[str] = []

    # Collect more than needed to account for G2P failures
    target = int(args.max_sentences * 1.5)

    for sentence in sentence_iter:
        cleaned = _clean_sentence(sentence)
        if not _is_valid_sentence(cleaned, args.min_length, args.max_length):
            continue
        if cleaned in seen:
            continue
        seen.add(cleaned)
        candidates.append(cleaned)

        if len(candidates) % 10000 == 0:
            print(f"  Collected {len(candidates)} candidate sentences...")

        if len(candidates) >= target:
            break

    print(f"Collected {len(candidates)} candidate sentences, shuffling...")
    rng.shuffle(candidates)

    # Process sentences in parallel
    print(f"Processing sentences with {args.workers} workers...")

    work_items = [(s, args.run_marine) for s in candidates]
    rows: List[Tuple[str, str, str, str, str]] = []

    with Pool(processes=args.workers) as pool:
        for i, result in enumerate(
            pool.imap(_process_sentence, work_items, chunksize=100)
        ):
            if result is None:
                continue

            sentence, phones, prosody, morpheme_count = result
            # Format: lang, grapheme (sentence), phones, prosody, is_oov
            # For sentence-level, is_oov is always "0" (not applicable)
            rows.append(("ja", sentence, phones, prosody, "0"))

            if len(rows) % 10000 == 0:
                print(f"  Processed {len(rows)} sentences...")

            if len(rows) >= args.max_sentences:
                break

    print(f"Successfully processed {len(rows)} sentences")

    # Split dev set if requested
    if args.dev_split > 0 and len(rows) > 100:
        dev_size = int(len(rows) * args.dev_split)
        rng.shuffle(rows)
        dev_rows = rows[:dev_size]
        train_rows = rows[dev_size:]

        _write_tsv(args.output, train_rows)
        _write_tsv(args.dev_output, dev_rows)
        print(f"Wrote {len(train_rows)} training rows to {args.output}")
        print(f"Wrote {len(dev_rows)} dev rows to {args.dev_output}")
    else:
        _write_tsv(args.output, rows)
        print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
