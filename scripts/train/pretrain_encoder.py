#!/usr/bin/env python3
"""
Masked Character Prediction pretraining for G2P encoder.

Pretrains the encoder on raw Japanese text (no phoneme labels needed)
using BERT-style masked language modeling: 15% of input characters are
masked (80% [MASK], 10% random, 10% keep), and the model predicts them.

Usage:
    python scripts/train/pretrain_encoder.py --config configs/train/ja_improved_v2.yaml \
        --text-file data/pretrain/ja_wiki_sentences.txt \
        --epochs 20 --batch-size 256

The pretrained encoder weights can be loaded via:
    train.pretrained_encoder: checkpoints/pretrained_enc/best_model.pt
"""
import argparse
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)

from g2p_utils import (  # noqa: E402
    ConformerConvModule,
    PositionalEncoding,
    Vocab,
    cleanup_distributed,
    init_distributed,
    is_main_process,
    load_env,
    resolve_device,
    set_seed,
)


class MaskedCharDataset(Dataset):
    """Dataset for masked character prediction pretraining."""

    def __init__(
        self,
        text_file: str,
        vocab: Vocab,
        max_len: int = 512,
        mask_prob: float = 0.15,
        max_samples: int = 0,
    ):
        self.vocab = vocab
        self.max_len = max_len
        self.mask_prob = mask_prob

        # Create MASK token id - use <unk> as mask token
        self.mask_id = vocab.unk_id

        self.lines: List[str] = []
        with open(text_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and len(line) <= max_len:
                    self.lines.append(line)
                    if max_samples and len(self.lines) >= max_samples:
                        break

    def __len__(self) -> int:
        return len(self.lines)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.lines[idx]
        chars = list(text)

        # Tokenize
        input_ids = [self.vocab.token_to_id.get(c, self.vocab.unk_id) for c in chars]
        labels = [-100] * len(input_ids)  # -100 = ignore in loss

        # Apply BERT-style masking
        for i in range(len(input_ids)):
            if random.random() < self.mask_prob:
                labels[i] = input_ids[i]  # Store original for prediction
                r = random.random()
                if r < 0.8:
                    input_ids[i] = self.mask_id  # 80% -> [MASK]
                elif r < 0.9:
                    # 10% -> random token
                    input_ids[i] = random.randint(4, len(self.vocab.tokens) - 1)
                # else 10% -> keep original

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def _collate_fn(batch: List[Dict[str, torch.Tensor]], pad_id: int = 0):
    """Pad sequences in batch."""
    max_len = max(b["input_ids"].size(0) for b in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)

    for i, b in enumerate(batch):
        seq_len = b["input_ids"].size(0)
        input_ids[i, :seq_len] = b["input_ids"]
        labels[i, :seq_len] = b["labels"]

    return {"input_ids": input_ids, "labels": labels}


class EncoderForPretraining(nn.Module):
    """Encoder + MLM head for pretraining."""

    def __init__(
        self,
        vocab: Vocab,
        d_model: int = 384,
        nhead: int = 6,
        num_encoder_layers: int = 6,
        dim_feedforward: int = 1536,
        dropout: float = 0.1,
        norm_first: bool = True,
        conformer: bool = False,
        conformer_kernel: int = 31,
    ):
        super().__init__()
        self.vocab = vocab
        self.d_model = d_model

        self.src_embed = nn.Embedding(
            len(vocab.tokens), d_model, padding_idx=vocab.pad_id
        )
        self.src_pos = PositionalEncoding(d_model, dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_encoder_layers, enable_nested_tensor=False
        )
        if norm_first:
            self.encoder_final_norm = nn.LayerNorm(d_model)
        else:
            self.encoder_final_norm = None

        self.conformer_modules = None
        if conformer:
            self.conformer_modules = nn.ModuleList([
                ConformerConvModule(d_model, conv_kernel=conformer_kernel, dropout=dropout)
                for _ in range(num_encoder_layers)
            ])

        # MLM head
        self.mlm_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, len(vocab.tokens)),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        pad_mask = input_ids == self.vocab.pad_id
        x = self.src_pos(self.src_embed(input_ids))

        if self.conformer_modules is not None:
            for layer, conv in zip(self.encoder.layers, self.conformer_modules):
                x = layer(x, src_key_padding_mask=pad_mask)
                x = conv(x)
        else:
            x = self.encoder(x, src_key_padding_mask=pad_mask)

        if self.encoder_final_norm is not None:
            x = self.encoder_final_norm(x)

        logits = self.mlm_head(x)
        return logits


def _load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pretrain G2P encoder with masked character prediction")
    ap.add_argument("--config", required=True, help="YAML config (for model architecture)")
    ap.add_argument("--text-file", required=True, help="Plain text file (one sentence per line)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--save-dir", default="checkpoints/pretrained_enc")
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    config = _load_config(args.config)
    load_env()
    set_seed(int(config.get("seed", 13)))

    vocab_cfg = config["vocab"]
    model_cfg = config["model"]

    src_vocab = Vocab.from_file(vocab_cfg["grapheme"])

    device = resolve_device(args.device or config.get("device", "auto"))
    dist_enabled, rank, world_size, local_rank = init_distributed(device)
    if dist_enabled and device.type == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)

    dataset = MaskedCharDataset(
        args.text_file, src_vocab,
        max_len=int(config.get("decode", {}).get("max_len", 512)),
        max_samples=args.max_samples,
    )
    if is_main_process(rank):
        print(f"Pretrain dataset: {len(dataset):,} sentences")

    collate = lambda batch: _collate_fn(batch, pad_id=src_vocab.pad_id)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=4, collate_fn=collate,
    )

    model = EncoderForPretraining(
        vocab=src_vocab,
        d_model=int(model_cfg.get("d_model", 384)),
        nhead=int(model_cfg.get("nhead", 6)),
        num_encoder_layers=int(model_cfg.get("num_encoder_layers", 6)),
        dim_feedforward=int(model_cfg.get("dim_feedforward", 1536)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        norm_first=bool(model_cfg.get("norm_first", True)),
        conformer=bool(model_cfg.get("conformer", False)),
        conformer_kernel=int(model_cfg.get("conformer_kernel", 31)),
    ).to(device)

    if is_main_process(rank):
        param_count = sum(p.numel() for p in model.parameters())
        print(f"Pretrain model parameters: {param_count:,}")

    if dist_enabled:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for step, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(input_ids) if not dist_enabled else model(input_ids)
                loss = loss_fn(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            n_batches += 1

            if step % 100 == 0 and is_main_process(rank):
                print(f"  epoch {epoch} step {step} loss {loss.item():.4f}", flush=True)

        avg_loss = total_loss / max(n_batches, 1)
        if is_main_process(rank):
            print(f"epoch {epoch} avg_loss {avg_loss:.4f}")

            raw_model = model.module if dist_enabled else model
            ckpt = {"model_state": raw_model.state_dict(), "epoch": epoch, "loss": avg_loss}
            torch.save(ckpt, save_dir / "model.pt")

            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(ckpt, save_dir / "best_model.pt")
                print(f"  New best model (loss={avg_loss:.4f})")

    cleanup_distributed()
    if is_main_process(rank):
        print(f"Pretraining complete. Best loss: {best_loss:.4f}")


if __name__ == "__main__":
    main()
