#!/usr/bin/env python3
"""
Fine-tune ByT5-small as a teacher model for G2P knowledge distillation.

The teacher model is used only during training to generate soft labels
and pseudo-labels. It is NOT deployed to mobile (no size constraint).

Usage (single GPU):
    python scripts/train/train_teacher.py \
        --train-tsv data/train/ja_sentence_train.tsv \
        --dev-tsv data/eval/ja_sentence_dev.tsv \
        --output-dir checkpoints/teacher_byt5 \
        --epochs 10 --batch-size 8

Usage (multi-GPU via torchrun):
    torchrun --nproc_per_node=4 scripts/train/train_teacher.py \
        --train-tsv data/train/ja_sentence_train.tsv \
        --dev-tsv data/eval/ja_sentence_dev.tsv \
        --output-dir checkpoints/teacher_byt5 \
        --epochs 10 --batch-size 8

Requirements:
    pip install transformers wandb
"""
import argparse
import csv
import os
import sys
from typing import Dict, List

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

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


def is_main_process(rank: int) -> bool:
    return rank <= 0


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
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--wandb-project", default="nn-g2p")
    ap.add_argument("--wandb-name", default="teacher_byt5")
    args = ap.parse_args()

    load_env()
    set_seed(42)

    # DDP setup
    dist_enabled = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    rank = -1
    local_rank = 0
    world_size = 1

    if dist_enabled:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)

    # wandb is required
    import wandb
    if not os.environ.get("WANDB_API_KEY"):
        print("Error: WANDB_API_KEY is not set. wandb is required for training.")
        sys.exit(1)

    if is_main_process(rank):
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_name,
            config={
                "model_name": args.model_name,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "max_samples": args.max_samples,
                "max_input_len": args.max_input_len,
                "max_target_len": args.max_target_len,
                "world_size": world_size,
            },
        )

    try:
        from transformers import AutoTokenizer, T5ForConditionalGeneration
    except ImportError:
        print("Error: `transformers` package required. Install with: pip install transformers")
        sys.exit(1)

    if dist_enabled:
        device = torch.device(f"cuda:{local_rank}")
    elif args.device and args.device != "auto":
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if is_main_process(rank):
        print(f"Loading model: {args.model_name}")
        if dist_enabled:
            print(f"DDP enabled: {world_size} GPUs")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = T5ForConditionalGeneration.from_pretrained(args.model_name).to(device)

    if is_main_process(rank):
        param_count = sum(p.numel() for p in model.parameters())
        print(f"Teacher model parameters: {param_count:,}")

    train_ds = G2PTeacherDataset(args.train_tsv, max_samples=args.max_samples)
    if is_main_process(rank):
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

    sampler = None
    shuffle = True
    if dist_enabled:
        sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
        shuffle = False

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=shuffle,
                        sampler=sampler, num_workers=4, collate_fn=collate_fn)

    # Wrap model with DDP
    if dist_enabled:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # ByT5 is unstable with fp16 AMP; use bf16 if available, else fp32
    use_amp = False
    amp_dtype = torch.float32
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            use_amp = True
            amp_dtype = torch.bfloat16
            if is_main_process(rank):
                print("Using bf16 AMP")
        else:
            if is_main_process(rank):
                print("bf16 not supported, using fp32 (no AMP)")

    os.makedirs(args.output_dir, exist_ok=True)
    best_loss = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)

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

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1
            global_step += 1

            if step % args.log_every == 0 and is_main_process(rank):
                print(f"  epoch {epoch} step {step} loss {loss.item():.4f}", flush=True)
                wandb.log({
                    "train/loss": loss.item(),
                    "train/epoch": epoch,
                    "train/step": global_step,
                    "train/lr": args.lr,
                })

        avg_loss = total_loss / max(n_batches, 1)
        if is_main_process(rank):
            print(f"epoch {epoch} avg_loss {avg_loss:.4f}")
            wandb.log({
                "epoch/avg_loss": avg_loss,
                "epoch/epoch": epoch,
            })

        # Save checkpoint (only on main process)
        if is_main_process(rank):
            save_model = model.module if dist_enabled else model
            save_model.save_pretrained(os.path.join(args.output_dir, "latest"))
            tokenizer.save_pretrained(os.path.join(args.output_dir, "latest"))

            if avg_loss < best_loss:
                best_loss = avg_loss
                save_model.save_pretrained(os.path.join(args.output_dir, "best"))
                tokenizer.save_pretrained(os.path.join(args.output_dir, "best"))
                print(f"  New best model (loss={avg_loss:.4f})")

        if dist_enabled:
            dist.barrier()

    if is_main_process(rank):
        print(f"Training complete. Best loss: {best_loss:.4f}")
        wandb.finish()

    if dist_enabled:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
