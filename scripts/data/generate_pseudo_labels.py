#!/usr/bin/env python3
"""
Generate pseudo-labels using a fine-tuned ByT5 teacher model.

Reads a plain text file (one sentence per line) and generates
phoneme labels using the teacher model. Output is a TSV file
compatible with G2P training data format.

Usage:
    python scripts/data/generate_pseudo_labels.py \
        --model-dir checkpoints/teacher_byt5/best \
        --text-file data/pretrain/ja_wiki_sentences.txt \
        --output data/train/ja_pseudo_5M.tsv \
        --batch-size 64 --beam-size 5
"""
import argparse
import csv
import os
import sys
from typing import List

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "train")
sys.path.append(TRAIN_DIR)

from g2p_utils import load_env, set_seed  # noqa: E402


def load_sentences(text_file: str, max_samples: int = 0) -> List[str]:
    """Load sentences from a plain text file."""
    sentences = []
    with open(text_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                sentences.append(line)
                if max_samples and len(sentences) >= max_samples:
                    break
    return sentences


def generate_labels(
    model,
    tokenizer,
    sentences: List[str],
    batch_size: int = 64,
    beam_size: int = 5,
    max_input_len: int = 256,
    max_output_len: int = 512,
    max_new_tokens: int = 0,
    device: torch.device = torch.device("cpu"),
    min_confidence: float = 0.0,
) -> List[dict]:
    """Generate phoneme labels for sentences using the teacher model."""
    results = []
    model.eval()

    for start in range(0, len(sentences), batch_size):
        batch_sents = sentences[start : start + batch_size]

        inputs = tokenizer(
            batch_sents,
            padding="longest",
            truncation=True,
            max_length=max_input_len,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            gen_kwargs = dict(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                num_beams=beam_size,
            )
            if max_new_tokens > 0:
                gen_kwargs["max_new_tokens"] = max_new_tokens
            else:
                gen_kwargs["max_length"] = max_output_len
            if min_confidence > 0:
                gen_kwargs["output_scores"] = True
                gen_kwargs["return_dict_in_generate"] = True
            outputs = model.generate(**gen_kwargs)

        sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs
        decoded = tokenizer.batch_decode(sequences, skip_special_tokens=True)

        # Compute sequence-level confidence (average log probability)
        if hasattr(outputs, "sequences_scores") and outputs.sequences_scores is not None:
            scores = outputs.sequences_scores.tolist()
        else:
            scores = [0.0] * len(decoded)

        for sent, phones_str, score in zip(batch_sents, decoded, scores):
            # Filter low-confidence predictions
            if min_confidence > 0 and score < min_confidence:
                continue
            results.append({
                "grapheme": sent,
                "phones": phones_str,
                "score": score,
            })

        if (start // batch_size) % 10 == 0:
            print(
                f"  Processed {min(start + batch_size, len(sentences)):,}/{len(sentences):,} sentences",
                flush=True,
            )

    return results


def write_tsv(results: List[dict], output_path: str, lang: str = "ja") -> None:
    """Write results to TSV format compatible with G2P training."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["lang", "grapheme", "phones", "prosody_or_stress", "is_oov"])
        for r in results:
            # Phones from teacher model are space-separated IPA
            writer.writerow([
                lang,
                r["grapheme"],
                r["phones"],
                "",  # prosody not available from teacher
                "0",
            ])


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate pseudo-labels with teacher model")
    ap.add_argument("--model-dir", required=True, help="Path to fine-tuned teacher model dir")
    ap.add_argument("--text-file", required=True, help="Plain text file (one sentence per line)")
    ap.add_argument("--output", required=True, help="Output TSV path")
    ap.add_argument("--lang", default="ja", help="Language code")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--max-input-len", type=int, default=256)
    ap.add_argument("--max-output-len", type=int, default=512)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=0,
                    help="Max new tokens to generate (0 = use --max-output-len)")
    ap.add_argument("--min-confidence", type=float, default=0.0,
                    help="Minimum sequence score to keep (0 = keep all)")
    ap.add_argument("--fp16", action="store_true",
                    help="Use FP16/BF16 for faster inference")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    load_env()
    set_seed(42)

    try:
        from transformers import AutoTokenizer, T5ForConditionalGeneration
    except ImportError:
        print("Error: `transformers` package required. Install with: pip install transformers")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.device and args.device != "auto":
        device = torch.device(args.device)

    print(f"Loading teacher model from {args.model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = T5ForConditionalGeneration.from_pretrained(args.model_dir).to(device)
    model.eval()

    if args.fp16 and device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            model = model.to(torch.bfloat16)
            print("Using BF16 inference")
        else:
            model = model.half()
            print("Using FP16 inference")

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Teacher model parameters: {param_count:,}")

    print(f"Loading sentences from {args.text_file}")
    sentences = load_sentences(args.text_file, max_samples=args.max_samples)
    print(f"Loaded {len(sentences):,} sentences")

    print("Generating pseudo-labels...")
    results = generate_labels(
        model=model,
        tokenizer=tokenizer,
        sentences=sentences,
        batch_size=args.batch_size,
        beam_size=args.beam_size,
        max_input_len=args.max_input_len,
        max_output_len=args.max_output_len,
        max_new_tokens=args.max_new_tokens,
        device=device,
        min_confidence=args.min_confidence,
    )

    print(f"Generated {len(results):,} pseudo-labels (filtered from {len(sentences):,} sentences)")

    write_tsv(results, args.output, lang=args.lang)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
