#!/usr/bin/env python3
"""
Evaluate ByT5 teacher model on G2P benchmarks.

Usage:
    python scripts/train/eval_teacher.py \
        --model-dir checkpoints/teacher_byt5/best \
        --tsv data/eval/ja_sentence_test.tsv \
        --beam-size 1

    python scripts/train/eval_teacher.py \
        --model-dir checkpoints/teacher_byt5/best \
        --tsv data/eval/ja_wikipron_converted.tsv \
        --normalize-ipa --beam-size 1
"""
import argparse
import csv
import os
import sys
import unicodedata
from typing import List, Tuple

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)

from g2p_utils import load_env, set_seed  # noqa: E402


def edit_distance(ref: List[str], hyp: List[str]) -> int:
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            if ref[i - 1] == hyp[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


IPA_NORMALIZE_MAP = {
    "\u0261": "g",       # ɡ -> g
    "\u027E": "r",       # ɾ -> r
    "\u0278": "F",       # ɸ -> F
    "\u0255": "sh",      # ɕ -> sh
    "\u0291": "j",       # ʑ -> j
    "\u026F": "u",       # ɯ -> u
    "\u2205": "",         # ∅ -> remove
    "\u02D0": ":",       # length mark ː
}

COMBINING_CHARS = {
    "\u0303",  # combining tilde
    "\u0329",  # combining vertical line below
    "\u032F",  # combining inverted breve below
    "\u0320",  # combining minus sign below
    "\u031E",  # combining down tack below
    "\u0325",  # combining ring below
    "\u030A",  # combining ring above
}


def normalize_ipa_phone(phone: str) -> List[str]:
    result = []
    for ch in unicodedata.normalize("NFD", phone):
        if ch in COMBINING_CHARS:
            continue
        if ch in IPA_NORMALIZE_MAP:
            mapped = IPA_NORMALIZE_MAP[ch]
            if mapped:
                result.append(mapped)
        else:
            result.append(ch)
    return result


def normalize_ipa_sequence(phones: List[str]) -> List[str]:
    out = []
    for p in phones:
        out.extend(normalize_ipa_phone(p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate ByT5 teacher model")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--beam-size", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--normalize-ipa", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    load_env()
    set_seed(42)

    from transformers import AutoTokenizer, T5ForConditionalGeneration

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.device and args.device != "auto":
        device = torch.device(args.device)

    print(f"Loading teacher model from {args.model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = T5ForConditionalGeneration.from_pretrained(args.model_dir).to(device)
    model.eval()

    # Load evaluation data
    samples: List[Tuple[str, str]] = []
    with open(args.tsv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            samples.append((row["grapheme"], row["phones"]))
            if args.max_samples and len(samples) >= args.max_samples:
                break
    print(f"Loaded {len(samples):,} evaluation samples")

    # Generate predictions in batches
    all_refs = []
    all_hyps = []
    total_edit = 0
    total_ref_len = 0
    total_correct = 0

    for start in range(0, len(samples), args.batch_size):
        batch = samples[start:start + args.batch_size]
        graphemes = [s[0] for s in batch]
        ref_phones_strs = [s[1] for s in batch]

        inputs = tokenizer(
            graphemes, padding=True, truncation=True,
            max_length=256, return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            if args.beam_size > 1:
                outputs = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_length=512,
                    num_beams=args.beam_size,
                )
            else:
                outputs = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_length=512,
                    do_sample=False,
                )

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)

        for ref_str, hyp_str in zip(ref_phones_strs, decoded):
            ref = ref_str.strip().split()
            hyp = hyp_str.strip().split()

            if args.normalize_ipa:
                ref = normalize_ipa_sequence(ref)
                hyp = normalize_ipa_sequence(hyp)

            ed = edit_distance(ref, hyp)
            total_edit += ed
            total_ref_len += len(ref)
            if ed == 0:
                total_correct += 1

            all_refs.append(ref)
            all_hyps.append(hyp)

        batch_idx = start // args.batch_size
        if batch_idx % 10 == 0:
            print(f"  Batch {batch_idx + 1}/{(len(samples) + args.batch_size - 1) // args.batch_size}",
                  flush=True)

    per = total_edit / total_ref_len if total_ref_len > 0 else 0
    wer = 1.0 - total_correct / len(samples) if samples else 0

    print(f"\nResults ({len(samples):,} samples, beam={args.beam_size}):")
    print(f"  PER: {per:.4%} ({total_edit}/{total_ref_len})")
    print(f"  WER: {wer:.4%} ({len(samples) - total_correct}/{len(samples)})")
    if args.normalize_ipa:
        print(f"  (IPA normalization applied)")


if __name__ == "__main__":
    main()
