#!/usr/bin/env python3
"""Fast GPU pseudo-label generation with length-sorted batching.

Optimizations over generate_pseudo_labels.py:
  1. Sort inputs by length to minimize padding waste
  2. Restore original order after generation
  3. Better progress logging (every batch)
"""
import argparse
import csv
import os
import sys
import time

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "train")
sys.path.append(TRAIN_DIR)

from g2p_utils import load_env, set_seed  # noqa: E402


def fast_decode_byt5(token_ids_batch):
    """Fast ByT5 decode: convert token IDs directly to UTF-8 strings.

    ByT5 token mapping: 0=<pad>, 1=</s>, 2=<unk>, 3-258=byte 0-255.
    This is ~10000x faster than tokenizer.batch_decode() for ByT5.
    """
    results = []
    for ids in token_ids_batch:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        byte_list = []
        for tid in ids:
            if tid < 3:  # skip special tokens
                continue
            byte_val = tid - 3
            if 0 <= byte_val <= 255:
                byte_list.append(byte_val)
        try:
            text = bytes(byte_list).decode("utf-8", errors="replace")
        except Exception:
            text = ""
        results.append(text)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--lang", default="ja")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    load_env()
    set_seed(42)

    # Ensure CUDA is available
    assert torch.cuda.is_available(), "CUDA not available!"
    print(f"CUDA devices: {torch.cuda.device_count()}", flush=True)

    from transformers import AutoTokenizer, T5ForConditionalGeneration

    device = torch.device(args.device)
    print(f"Loading model to {device} in FP16", flush=True)
    model = T5ForConditionalGeneration.from_pretrained(
        args.model_dir, torch_dtype=torch.float16
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model.eval()

    print(f"Model device: {next(model.parameters()).device}, dtype: {next(model.parameters()).dtype}", flush=True)

    # Load and sort by length
    with open(args.text_file, "r") as f:
        words = [l.strip() for l in f if l.strip()]
    print(f"Loaded {len(words):,} words", flush=True)

    # Create index-sorted pairs for length-sorted batching
    indexed = sorted(enumerate(words), key=lambda x: len(x[1]))

    results = [None] * len(words)
    total_batches = (len(indexed) + args.batch_size - 1) // args.batch_size
    t_start = time.time()
    processed = 0

    for batch_idx in range(0, len(indexed), args.batch_size):
        batch_items = indexed[batch_idx:batch_idx + args.batch_size]
        batch_indices = [item[0] for item in batch_items]
        batch_words = [item[1] for item in batch_items]

        inputs = tokenizer(
            batch_words, padding="longest", truncation=True,
            max_length=256, return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                num_beams=1,
                max_new_tokens=args.max_new_tokens,
            )

        decoded = fast_decode_byt5(outputs)

        for idx, word, phones in zip(batch_indices, batch_words, decoded):
            results[idx] = (word, phones)

        processed += len(batch_words)
        elapsed = time.time() - t_start
        rate = processed / elapsed
        eta = (len(words) - processed) / rate if rate > 0 else 0
        bn = batch_idx // args.batch_size + 1
        if bn % 50 == 0 or bn <= 3:
            print(
                f"  Batch {bn}/{total_batches}: "
                f"{processed:,}/{len(words):,} ({rate:.0f} w/s, ETA {eta:.0f}s)",
                flush=True,
            )

    elapsed = time.time() - t_start
    print(f"Done: {len(words):,} words in {elapsed:.0f}s ({len(words)/elapsed:.0f} w/s)", flush=True)

    # Write TSV
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["lang", "grapheme", "phones", "prosody_or_stress", "is_oov"])
        for item in results:
            if item is not None:
                w.writerow([args.lang, item[0], item[1], "", "0"])

    print(f"Saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
