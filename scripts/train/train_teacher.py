#!/usr/bin/env python3
"""
Fine-tune ByT5-small as a teacher model for G2P knowledge distillation.

The teacher model is used only during training to generate soft labels
and pseudo-labels. It is NOT deployed to mobile (no size constraint).

Usage:
    python scripts/train/train_teacher.py \
        --train-tsv data/train/ja_sentence_train.tsv \
        --dev-tsv data/eval/ja_sentence_dev.tsv \
        --output-dir checkpoints/teacher_byt5 \
        --epochs 10 --batch-size 32

Requirements:
    pip install transformers
"""
import argparse
import csv
import os
import sys
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)

from g2p_utils import load_env, set_seed  # noqa: E402


class G2PTeacherDataset(Dataset):
    """Dataset for teacher model training: grapheme -> phones string."""

    def __init__(self, tsv_path: str, max_samples: int = 0):
        self.samples: List[Dict[str, str]] = []
        with open(tsv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                self.samples.append({
                    "input": row["grapheme"],
                    "target": row["phones"],
                })
                if max_samples and len(self.samples) >= max_samples:
                    break

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        return self.samples[idx]


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune ByT5 teacher for G2P")
    ap.add_argument("--train-tsv", required=True)
    ap.add_argument("--dev-tsv", default="")
    ap.add_argument("--output-dir", default="checkpoints/teacher_byt5")
    ap.add_argument("--model-name", default="google/byt5-small",
                    help="HuggingFace model name (byt5-small: 300M params)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--max-input-len", type=int, default=256)
    ap.add_argument("--max-target-len", type=int, default=512)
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

    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = T5ForConditionalGeneration.from_pretrained(args.model_name).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Teacher model parameters: {param_count:,}")

    train_ds = G2PTeacherDataset(args.train_tsv, max_samples=args.max_samples)
    print(f"Training samples: {len(train_ds):,}")

    def collate_fn(batch):
        inputs = [s["input"] for s in batch]
        targets = [s["target"] for s in batch]
        input_enc = tokenizer(inputs, padding=True, truncation=True,
                              max_length=args.max_input_len, return_tensors="pt")
        target_enc = tokenizer(targets, padding=True, truncation=True,
                               max_length=args.max_target_len, return_tensors="pt")
        labels = target_enc["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        return {
            "input_ids": input_enc["input_ids"],
            "attention_mask": input_enc["attention_mask"],
            "labels": labels,
        }

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=4, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # ByT5 is unstable with fp16 AMP on T4; use bf16 if available, else fp32
    use_amp = False
    amp_dtype = torch.float32
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            use_amp = True
            amp_dtype = torch.bfloat16
            print("Using bf16 AMP")
        else:
            print("bf16 not supported, using fp32 (no AMP)")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    os.makedirs(args.output_dir, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for step, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1

            if step % 100 == 0:
                print(f"  epoch {epoch} step {step} loss {loss.item():.4f}", flush=True)

        avg_loss = total_loss / max(n_batches, 1)
        print(f"epoch {epoch} avg_loss {avg_loss:.4f}")

        # Save checkpoint
        model.save_pretrained(os.path.join(args.output_dir, "latest"))
        tokenizer.save_pretrained(os.path.join(args.output_dir, "latest"))

        if avg_loss < best_loss:
            best_loss = avg_loss
            model.save_pretrained(os.path.join(args.output_dir, "best"))
            tokenizer.save_pretrained(os.path.join(args.output_dir, "best"))
            print(f"  New best model (loss={avg_loss:.4f})")

    print(f"Training complete. Best loss: {best_loss:.4f}")


if __name__ == "__main__":
    main()
