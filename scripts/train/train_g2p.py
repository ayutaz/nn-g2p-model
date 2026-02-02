#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)

from g2p_utils import (  # noqa: E402
    G2PDataset,
    G2PModel,
    Vocab,
    cleanup_distributed,
    init_distributed,
    is_main_process,
    load_env,
    make_collate_fn,
    reduce_sum,
    resolve_device,
    set_seed,
)


def _load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _override(config: Dict[str, Any], args: argparse.Namespace) -> None:
    if args.device:
        config["device"] = args.device
    if args.max_samples is not None:
        config.setdefault("data", {})["max_samples"] = args.max_samples
    if args.epochs is not None:
        config.setdefault("train", {})["epochs"] = args.epochs


def main() -> None:
    ap = argparse.ArgumentParser(description="Train G2P Transformer model")
    ap.add_argument("--config", required=True, help="YAML config path")
    ap.add_argument("--device", default="", help="Override device (cpu/cuda/mps)")
    ap.add_argument("--max-samples", type=int, default=None, help="Limit samples")
    ap.add_argument("--epochs", type=int, default=None, help="Override epochs")
    args = ap.parse_args()

    config = _load_config(args.config)
    _override(config, args)

    load_env()

    seed = int(config.get("seed", 13))
    set_seed(seed)

    device = resolve_device(config.get("device", "auto"))
    dist_enabled, rank, world_size, local_rank = init_distributed(device)
    if dist_enabled and device.type == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)

    lang = config["lang"]
    data_cfg = config["data"]
    vocab_cfg = config["vocab"]
    model_cfg = config["model"]
    train_cfg = config["train"]
    wandb_cfg = train_cfg.get("wandb", {})
    if wandb_cfg.get("enabled") and not os.environ.get("WANDB_API_KEY"):
        raise SystemExit(
            "WANDB_API_KEY is not set. Set it in the environment or .env before training."
        )

    src_vocab = Vocab.from_file(vocab_cfg["grapheme"])
    phone_vocab = Vocab.from_file(vocab_cfg["phones"])
    prosody_vocab = Vocab.from_file(vocab_cfg["prosody_or_stress"])

    train_path = data_cfg["train_tsv"]
    max_samples = int(data_cfg.get("max_samples", 0) or 0)
    dataset = G2PDataset(train_path, lang=lang, max_samples=max_samples)

    batch_size = int(train_cfg.get("batch_size", 64))
    shuffle = bool(data_cfg.get("shuffle", True))
    num_workers = int(data_cfg.get("num_workers", 0))

    collate_fn = make_collate_fn(src_vocab, phone_vocab, prosody_vocab)
    sampler = None
    if dist_enabled:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=shuffle)
        shuffle = False
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    model = G2PModel(
        src_vocab,
        phone_vocab,
        prosody_vocab,
        d_model=int(model_cfg.get("d_model", 256)),
        nhead=int(model_cfg.get("nhead", 4)),
        num_encoder_layers=int(model_cfg.get("num_encoder_layers", 4)),
        num_decoder_layers=int(model_cfg.get("num_decoder_layers", 4)),
        dim_feedforward=int(model_cfg.get("dim_feedforward", 1024)),
        dropout=float(model_cfg.get("dropout", 0.1)),
    ).to(device)
    if dist_enabled:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
        )

    label_smoothing = float(train_cfg.get("label_smoothing", 0.0))
    phone_loss_fn = nn.CrossEntropyLoss(
        ignore_index=phone_vocab.pad_id, label_smoothing=label_smoothing
    )
    prosody_loss_fn = nn.CrossEntropyLoss(
        ignore_index=prosody_vocab.pad_id, label_smoothing=label_smoothing
    )

    loss_weights = train_cfg.get("loss_weights", {})
    w_phone = float(loss_weights.get("phones", 1.0))
    w_prosody = float(loss_weights.get("prosody_or_stress", 1.0))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )

    grad_clip = float(train_cfg.get("grad_clip", 0.0))
    epochs = int(train_cfg.get("epochs", 1))
    max_steps = int(train_cfg.get("max_steps", 0))
    log_every = int(train_cfg.get("log_every", 100))
    if log_every <= 0:
        log_every = 1

    save_dir = Path(train_cfg.get("save_dir", "checkpoints"))
    save_name = train_cfg.get("save_name", "model.pt")
    save_dir.mkdir(parents=True, exist_ok=True)

    use_wandb = False
    wandb_run = None
    if wandb_cfg.get("enabled") and is_main_process(rank):
        try:
            import wandb

            use_wandb = True
            wandb_run = wandb.init(
                project=wandb_cfg.get("project", "nn-g2p"),
                name=wandb_cfg.get("name", f"{lang}_train"),
                config=config,
            )
        except Exception as exc:
            print(f"wandb disabled: {exc}")

    amp_cfg = train_cfg.get("amp", None)
    use_amp = (
        bool(amp_cfg) and device.type == "cuda"
        if amp_cfg is not None
        else (device.type == "cuda")
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    global_step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        running_loss = 0.0
        running_phone = 0.0
        running_prosody = 0.0
        epoch_loss = 0.0
        epoch_phone = 0.0
        epoch_prosody = 0.0
        num_batches = len(loader)
        for step, batch in enumerate(loader, start=1):
            src = batch["src"].to(device)
            phones = batch["phones"].to(device)
            prosody = batch["prosody"].to(device)

            phones_in = phones[:, :-1]
            phones_out = phones[:, 1:]
            prosody_in = prosody[:, :-1]
            prosody_out = prosody[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                phone_logits, prosody_logits = model(src, phones_in, prosody_in)

                phone_loss = phone_loss_fn(
                    phone_logits.reshape(-1, phone_logits.size(-1)),
                    phones_out.reshape(-1),
                )
                prosody_loss = prosody_loss_fn(
                    prosody_logits.reshape(-1, prosody_logits.size(-1)),
                    prosody_out.reshape(-1),
                )

                loss = w_phone * phone_loss + w_prosody * prosody_loss

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            loss_val = loss.item()
            phone_val = phone_loss.item()
            prosody_val = prosody_loss.item()
            running_loss += loss_val
            running_phone += phone_val
            running_prosody += prosody_val
            epoch_loss += loss_val
            epoch_phone += phone_val
            epoch_prosody += prosody_val
            global_step += 1

            if (step % log_every == 0 or step == num_batches) and is_main_process(rank):
                denom = log_every if step % log_every == 0 else (step % log_every)
                denom = denom or log_every or 1
                avg_loss = running_loss / denom
                avg_phone = running_phone / denom
                avg_prosody = running_prosody / denom
                lr = optimizer.param_groups[0]["lr"]
                print(
                    f"epoch {epoch} step {step} loss {avg_loss:.4f} "
                    f"(phone {avg_phone:.4f}, prosody {avg_prosody:.4f})"
                )
                if use_wandb and wandb_run:
                    wandb_run.log(
                        {
                            "train/loss": avg_loss,
                            "train/loss_phone": avg_phone,
                            "train/loss_prosody": avg_prosody,
                            "train/epoch": epoch,
                            "train/step": global_step,
                            "train/lr": lr,
                        }
                    )
                running_loss = 0.0
                running_phone = 0.0
                running_prosody = 0.0

            if max_steps and global_step >= max_steps:
                break

        epoch_loss_sum = reduce_sum(epoch_loss, device)
        epoch_phone_sum = reduce_sum(epoch_phone, device)
        epoch_prosody_sum = reduce_sum(epoch_prosody, device)
        epoch_batches = reduce_sum(float(num_batches), device)

        if is_main_process(rank):
            ckpt_path = save_dir / save_name
            state_dict = model.module.state_dict() if dist_enabled else model.state_dict()
            torch.save(
                {
                    "model_state": state_dict,
                    "config": config,
                },
                ckpt_path,
            )
            print(f"Saved checkpoint to {ckpt_path}")

            if use_wandb and wandb_run and epoch_batches:
                wandb_run.log(
                    {
                        "train/epoch_loss": epoch_loss_sum / epoch_batches,
                        "train/epoch_loss_phone": epoch_phone_sum / epoch_batches,
                        "train/epoch_loss_prosody": epoch_prosody_sum / epoch_batches,
                        "train/epoch": epoch,
                        "train/step": global_step,
                    }
                )

        if max_steps and global_step >= max_steps:
            break

    if use_wandb and wandb_run:
        wandb_run.finish()

    cleanup_distributed()


if __name__ == "__main__":
    main()
