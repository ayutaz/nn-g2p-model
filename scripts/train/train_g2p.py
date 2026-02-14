#!/usr/bin/env python3
import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)

from g2p_utils import (  # noqa: E402
    CurriculumScheduler,
    FocalLoss,
    G2PDataset,
    G2PModel,
    MixedG2PDataset,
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


def _build_scheduler(optimizer, train_cfg, steps_per_epoch, epochs):
    """Build LR scheduler with linear warmup + cosine decay, or None."""
    sched_cfg = train_cfg.get("scheduler")
    if not sched_cfg:
        return None
    warmup_steps = int(sched_cfg.get("warmup_steps", 500))
    min_lr = float(sched_cfg.get("min_lr", 1e-6))
    base_lr = optimizer.param_groups[0]["lr"]
    total_steps = steps_per_epoch * epochs

    def lr_lambda(step):
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_lr / base_lr, cosine)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def _validate(model, val_loader, phone_loss_fn, prosody_loss_fn,
              w_phone, w_prosody, device, use_amp, use_ctc,
              joint_ctc=False):
    """Run validation and return (avg_loss, avg_phone_loss, avg_prosody_loss)."""
    model.eval()
    total_loss = 0.0
    total_phone = 0.0
    total_prosody = 0.0
    n = 0
    for batch in val_loader:
        src = batch["src"].to(device)
        phones = batch["phones"].to(device)
        prosody = batch["prosody"].to(device)

        with torch.cuda.amp.autocast(enabled=use_amp):
            if use_ctc and not joint_ctc:
                phone_logits, prosody_logits = model(src)
                # CTC loss
                src_pad_mask = src == model.src_vocab.pad_id
                input_lengths = (~src_pad_mask).sum(dim=1)

                # Phone CTC target: strip bos/eos
                phone_targets = []
                phone_target_lengths = []
                for i in range(phones.size(0)):
                    toks = phones[i].tolist()
                    toks = [t for t in toks if t not in (model.phone_vocab.pad_id, model.phone_vocab.bos_id, model.phone_vocab.eos_id)]
                    phone_targets.extend(toks)
                    phone_target_lengths.append(len(toks))

                prosody_targets = []
                prosody_target_lengths = []
                for i in range(prosody.size(0)):
                    toks = prosody[i].tolist()
                    toks = [t for t in toks if t not in (model.prosody_vocab.pad_id, model.prosody_vocab.bos_id, model.prosody_vocab.eos_id)]
                    prosody_targets.extend(toks)
                    prosody_target_lengths.append(len(toks))

                phone_log_probs = phone_logits.log_softmax(2).permute(1, 0, 2)
                prosody_log_probs = prosody_logits.log_softmax(2).permute(1, 0, 2)

                phone_loss = phone_loss_fn(
                    phone_log_probs,
                    torch.tensor(phone_targets, dtype=torch.long, device=device),
                    input_lengths,
                    torch.tensor(phone_target_lengths, dtype=torch.long, device=device),
                )
                prosody_loss = prosody_loss_fn(
                    prosody_log_probs,
                    torch.tensor(prosody_targets, dtype=torch.long, device=device),
                    input_lengths,
                    torch.tensor(prosody_target_lengths, dtype=torch.long, device=device),
                )
            else:
                phones_in = phones[:, :-1]
                phones_out = phones[:, 1:]
                prosody_in = prosody[:, :-1]
                prosody_out = prosody[:, 1:]

                if joint_ctc:
                    phone_logits, prosody_logits, _, _ = model(src, phones_in, prosody_in)
                else:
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

        total_loss += loss.item()
        total_phone += phone_loss.item()
        total_prosody += prosody_loss.item()
        n += 1

    if n == 0:
        return 0.0, 0.0, 0.0
    return total_loss / n, total_phone / n, total_prosody / n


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

    use_rope = bool(model_cfg.get("rope", False))
    use_ctc = bool(model_cfg.get("ctc", False))

    train_path = data_cfg["train_tsv"]
    max_samples = int(data_cfg.get("max_samples", 0) or 0)

    # Curriculum learning config
    curriculum_cfg = train_cfg.get("curriculum", {})
    use_curriculum = bool(curriculum_cfg.get("enabled", False)) and lang == "ja"
    curriculum_scheduler = None
    if use_curriculum:
        curriculum_scheduler = CurriculumScheduler(
            stage1_epochs=int(curriculum_cfg.get("stage1_epochs", 30)),
            stage2_epochs=int(curriculum_cfg.get("stage2_epochs", 60)),
        )
        if is_main_process(rank):
            print(f"Curriculum learning enabled: stages at {curriculum_cfg.get('stage1_epochs', 30)}/{curriculum_cfg.get('stage2_epochs', 60)} epochs")

    # Mixed dataset (word + sentence level)
    word_tsv = data_cfg.get("word_tsv")
    word_ratio = float(data_cfg.get("word_ratio", 0.0))

    # Knowledge distillation: pseudo-label dataset
    kd_cfg = train_cfg.get("kd", {})
    pseudo_label_tsv = kd_cfg.get("pseudo_label_tsv", "")
    kd_alpha = float(kd_cfg.get("alpha", 0.0))
    kd_loader = None

    if pseudo_label_tsv and os.path.exists(pseudo_label_tsv) and kd_alpha > 0:
        kd_dataset = G2PDataset(pseudo_label_tsv, lang=lang, max_samples=max_samples)
        if is_main_process(rank):
            print(f"KD pseudo-label dataset: {len(kd_dataset):,} samples (alpha={kd_alpha})")

    # Initial dataset (curriculum stage will be set per epoch if enabled)
    initial_stage = curriculum_scheduler.get_stage(1) if curriculum_scheduler else None
    if word_tsv and os.path.exists(word_tsv) and word_ratio > 0:
        dataset = MixedG2PDataset(
            word_path=word_tsv, sentence_path=train_path,
            lang=lang, word_ratio=word_ratio, max_samples=max_samples,
        )
        if is_main_process(rank):
            print(f"Mixed dataset: {len(dataset):,} samples (word_ratio={word_ratio})")
    else:
        dataset = G2PDataset(train_path, lang=lang, max_samples=max_samples, curriculum_stage=initial_stage)

    batch_size = int(train_cfg.get("batch_size", 64))
    shuffle = bool(data_cfg.get("shuffle", True))
    num_workers = int(data_cfg.get("num_workers", 0))

    collate_fn = make_collate_fn(src_vocab, phone_vocab, prosody_vocab)

    def create_loader(ds, dist_enabled, world_size, rank, shuffle_flag):
        sampler = None
        actual_shuffle = shuffle_flag
        if dist_enabled:
            sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=shuffle_flag)
            actual_shuffle = False
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=actual_shuffle,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
        ), sampler

    loader, sampler = create_loader(dataset, dist_enabled, world_size, rank, shuffle)

    # KD pseudo-label loader
    if pseudo_label_tsv and os.path.exists(pseudo_label_tsv) and kd_alpha > 0:
        kd_loader, _ = create_loader(kd_dataset, dist_enabled, world_size, rank, shuffle)

    # Validation loader
    val_loader = None
    dev_tsv = data_cfg.get("dev_tsv")
    if dev_tsv and os.path.exists(dev_tsv):
        val_dataset = G2PDataset(dev_tsv, lang=lang, max_samples=max_samples)
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )

    norm_first = bool(model_cfg.get("norm_first", False))
    shared_decoder = bool(model_cfg.get("shared_decoder", False))
    conformer = bool(model_cfg.get("conformer", False))
    conformer_kernel = int(model_cfg.get("conformer_kernel", 31))
    joint_ctc = bool(model_cfg.get("joint_ctc", False))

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
        use_rope=use_rope,
        use_ctc=use_ctc,
        norm_first=norm_first,
        shared_decoder=shared_decoder,
        conformer=conformer,
        conformer_kernel=conformer_kernel,
        joint_ctc=joint_ctc,
    ).to(device)

    # Load pretrained encoder weights (Phase 4: encoder pretraining)
    pretrained_encoder = train_cfg.get("pretrained_encoder")
    if pretrained_encoder and os.path.exists(pretrained_encoder):
        if is_main_process(rank):
            print(f"Loading pretrained encoder from {pretrained_encoder}")
        enc_ckpt = torch.load(pretrained_encoder, map_location=device)
        enc_state = enc_ckpt.get("model_state", enc_ckpt)
        # Only load src_embed + encoder weights
        model_state = model.state_dict()
        loaded = 0
        for k, v in enc_state.items():
            if k.startswith("src_embed.") or k.startswith("src_pos.") or k.startswith("encoder.") or k.startswith("encoder_final_norm."):
                if k in model_state and model_state[k].shape == v.shape:
                    model_state[k] = v
                    loaded += 1
        model.load_state_dict(model_state)
        if is_main_process(rank):
            print(f"Loaded {loaded} encoder parameters from pretrained checkpoint")

    # Load pretrained checkpoint if specified (for fine-tuning)
    resume_from = train_cfg.get("resume_from")
    if resume_from and os.path.exists(resume_from):
        if is_main_process(rank):
            print(f"Loading pretrained weights from {resume_from}")
        ckpt = torch.load(resume_from, map_location=device)
        ckpt_state = ckpt["model_state"]

        # Handle vocab size mismatch (e.g. M7 44 phones → M8 46 phones)
        model_state = model.state_dict()
        resized_keys = []
        for key in list(ckpt_state.keys()):
            if key in model_state and ckpt_state[key].shape != model_state[key].shape:
                old_tensor = ckpt_state[key]
                new_shape = model_state[key].shape
                if is_main_process(rank):
                    print(f"Resizing '{key}': {list(old_tensor.shape)} → {list(new_shape)}")
                # Expand tensor: copy old weights, init new rows with mean of non-special tokens
                new_tensor = model_state[key].clone()  # random init as baseline
                # Copy overlapping region
                slices = tuple(slice(0, min(o, n)) for o, n in zip(old_tensor.shape, new_shape))
                new_tensor[slices] = old_tensor[slices]
                # For embedding/output weight (2D): init new rows with mean of existing non-special rows
                if old_tensor.dim() == 2 and new_shape[0] > old_tensor.shape[0]:
                    num_special = 4  # <pad>, <unk>, <s>, </s>
                    if old_tensor.shape[0] > num_special:
                        mean_vec = old_tensor[num_special:].mean(dim=0)
                        for row_idx in range(old_tensor.shape[0], new_shape[0]):
                            new_tensor[row_idx] = mean_vec
                # For bias (1D): init new entries with mean of existing non-special entries
                if old_tensor.dim() == 1 and new_shape[0] > old_tensor.shape[0]:
                    num_special = 4
                    if old_tensor.shape[0] > num_special:
                        mean_val = old_tensor[num_special:].mean()
                        new_tensor[old_tensor.shape[0]:] = mean_val
                ckpt_state[key] = new_tensor
                resized_keys.append(key)

        missing, unexpected = model.load_state_dict(ckpt_state, strict=False)
        if is_main_process(rank):
            if resized_keys:
                print(f"Resized {len(resized_keys)} parameters for vocab expansion: {resized_keys}")
            if missing:
                print(f"Resume: {len(missing)} new parameters (randomly initialized): {missing[:5]}{'...' if len(missing) > 5 else ''}")
            if unexpected:
                print(f"Resume: {len(unexpected)} unexpected keys ignored: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")
            if not missing and not unexpected and not resized_keys:
                print("Pretrained weights loaded successfully (exact match)")

    # Freeze encoder/decoder layers for fine-tuning
    freeze_encoder = bool(train_cfg.get("freeze_encoder", False))
    freeze_phone_decoder = bool(train_cfg.get("freeze_phone_decoder", False))

    if freeze_encoder:
        for param in model.src_embed.parameters():
            param.requires_grad = False
        for param in model.encoder.parameters():
            param.requires_grad = False
        if is_main_process(rank):
            print("Encoder frozen (src_embed + encoder layers)")

    if freeze_phone_decoder:
        for param in model.phone_embed.parameters():
            param.requires_grad = False
        if hasattr(model, "phone_decoder"):
            for param in model.phone_decoder.parameters():
                param.requires_grad = False
        for param in model.phone_out.parameters():
            param.requires_grad = False
        if is_main_process(rank):
            print("Phone decoder frozen (phone_embed + phone_decoder + phone_out)")

    if is_main_process(rank):
        param_count = sum(p.numel() for p in model.parameters())
        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model parameters: {param_count:,} (trainable: {trainable_count:,})")

    if dist_enabled:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
        )

    label_smoothing = float(train_cfg.get("label_smoothing", 0.0))

    # Focal loss config
    focal_cfg = train_cfg.get("focal_loss", {})
    use_focal = bool(focal_cfg.get("enabled", False))
    focal_gamma = float(focal_cfg.get("gamma", 2.0))

    if use_ctc:
        # CTC uses blank_id=0 (we use pad_id=0 as blank for CTC)
        phone_blank_id = phone_vocab.blank_id if phone_vocab.blank_id is not None else phone_vocab.pad_id
        prosody_blank_id = prosody_vocab.blank_id if prosody_vocab.blank_id is not None else prosody_vocab.pad_id
        phone_loss_fn = nn.CTCLoss(blank=phone_blank_id, zero_infinity=True)
        prosody_loss_fn = nn.CTCLoss(blank=prosody_blank_id, zero_infinity=True)
    elif use_focal:
        # Build per-class alpha tensor for phones if configured
        phone_class_weights = focal_cfg.get("phone_class_weights", {})
        phone_alpha = None
        if phone_class_weights:
            phone_alpha = torch.ones(len(phone_vocab.tokens))
            for symbol, weight in phone_class_weights.items():
                idx = phone_vocab.token_to_id.get(symbol)
                if idx is not None:
                    phone_alpha[idx] = float(weight)
                elif is_main_process(rank):
                    print(f"Warning: phone_class_weights symbol '{symbol}' not in vocab")
            if is_main_process(rank):
                weighted = {s: w for s, w in phone_class_weights.items()
                            if s in phone_vocab.token_to_id}
                print(f"Phone per-class alpha: {weighted}")
        phone_loss_fn = FocalLoss(
            gamma=focal_gamma,
            alpha=phone_alpha,
            label_smoothing=label_smoothing,
            ignore_index=phone_vocab.pad_id,
        )
        # Build per-class alpha tensor for prosody if configured
        prosody_class_weights = focal_cfg.get("prosody_class_weights", {})
        prosody_alpha = None
        if prosody_class_weights:
            prosody_alpha = torch.ones(len(prosody_vocab.tokens))
            for symbol, weight in prosody_class_weights.items():
                idx = prosody_vocab.token_to_id.get(symbol)
                if idx is not None:
                    prosody_alpha[idx] = float(weight)
                elif is_main_process(rank):
                    print(f"Warning: prosody_class_weights symbol '{symbol}' not in vocab")
            if is_main_process(rank):
                weighted = {s: w for s, w in prosody_class_weights.items()
                            if s in prosody_vocab.token_to_id}
                print(f"Prosody per-class alpha: {weighted}")
        prosody_loss_fn = FocalLoss(
            gamma=focal_gamma,
            alpha=prosody_alpha,
            label_smoothing=label_smoothing,
            ignore_index=prosody_vocab.pad_id,
        )
        if is_main_process(rank):
            print(f"Using Focal Loss with gamma={focal_gamma}")
    else:
        phone_loss_fn = nn.CrossEntropyLoss(
            ignore_index=phone_vocab.pad_id, label_smoothing=label_smoothing
        )
        prosody_loss_fn = nn.CrossEntropyLoss(
            ignore_index=prosody_vocab.pad_id, label_smoothing=label_smoothing
        )

    loss_weights = train_cfg.get("loss_weights", {})
    w_phone = float(loss_weights.get("phones", 1.0))
    w_prosody = float(loss_weights.get("prosody_or_stress", 1.0))
    w_ctc = float(loss_weights.get("ctc", 0.0))

    # Joint CTC loss functions (when using joint CTC + Attention)
    ctc_phone_loss_fn = None
    ctc_prosody_loss_fn = None
    if joint_ctc:
        phone_blank_id = phone_vocab.blank_id if phone_vocab.blank_id is not None else phone_vocab.pad_id
        prosody_blank_id = prosody_vocab.blank_id if prosody_vocab.blank_id is not None else prosody_vocab.pad_id
        ctc_phone_loss_fn = nn.CTCLoss(blank=phone_blank_id, zero_infinity=True)
        ctc_prosody_loss_fn = nn.CTCLoss(blank=prosody_blank_id, zero_infinity=True)
        if is_main_process(rank):
            print(f"Joint CTC/Attention training enabled (w_ctc={w_ctc})")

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

    # R-Drop regularization
    r_drop_alpha = float(train_cfg.get("r_drop_alpha", 0.0))
    if r_drop_alpha > 0 and is_main_process(rank):
        print(f"R-Drop regularization enabled (alpha={r_drop_alpha})")

    # Scheduled sampling
    scheduled_sampling_max = float(train_cfg.get("scheduled_sampling_max", 0.0))
    scheduled_sampling_warmup = int(train_cfg.get("scheduled_sampling_warmup", 20))
    if scheduled_sampling_max > 0 and is_main_process(rank):
        print(f"Scheduled sampling enabled (max_p={scheduled_sampling_max}, warmup={scheduled_sampling_warmup} epochs)")

    # LR scheduler
    scheduler = _build_scheduler(optimizer, train_cfg, len(loader), epochs)

    save_dir = Path(train_cfg.get("save_dir", "checkpoints"))
    save_name = train_cfg.get("save_name", "model.pt")
    save_dir.mkdir(parents=True, exist_ok=True)

    # Early stopping config
    es_cfg = train_cfg.get("early_stopping", {})
    es_patience = int(es_cfg.get("patience", 0))
    es_min_delta = float(es_cfg.get("min_delta", 0.0))
    es_counter = 0
    best_val_loss = float("inf")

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

    # Get the raw model for CTC attribute access
    raw_model = model.module if dist_enabled else model

    global_step = 0
    current_curriculum_stage = initial_stage
    for epoch in range(1, epochs + 1):
        # Update curriculum stage if enabled
        if curriculum_scheduler:
            new_stage = curriculum_scheduler.get_stage(epoch)
            if new_stage != current_curriculum_stage:
                current_curriculum_stage = new_stage
                if is_main_process(rank):
                    stage_name = curriculum_scheduler.get_stage_name(new_stage)
                    print(f"Curriculum: switching to {stage_name}")
                # Reload dataset with new stage
                dataset = G2PDataset(
                    train_path, lang=lang, max_samples=max_samples,
                    curriculum_stage=current_curriculum_stage
                )
                loader, sampler = create_loader(dataset, dist_enabled, world_size, rank, shuffle)
                if is_main_process(rank):
                    print(f"Dataset size: {len(dataset):,} samples")

        # KD iterator (recreated each epoch)
        kd_iter = None
        if kd_loader is not None:
            kd_iter = iter(kd_loader)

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

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                if use_ctc and not joint_ctc:
                    phone_logits, prosody_logits = model(src)

                    src_pad_mask = src == raw_model.src_vocab.pad_id
                    input_lengths = (~src_pad_mask).sum(dim=1)

                    # Phone CTC targets: strip special tokens
                    phone_targets = []
                    phone_target_lengths = []
                    for i in range(phones.size(0)):
                        toks = phones[i].tolist()
                        toks = [t for t in toks if t not in (raw_model.phone_vocab.pad_id, raw_model.phone_vocab.bos_id, raw_model.phone_vocab.eos_id)]
                        phone_targets.extend(toks)
                        phone_target_lengths.append(len(toks))

                    prosody_targets = []
                    prosody_target_lengths = []
                    for i in range(prosody.size(0)):
                        toks = prosody[i].tolist()
                        toks = [t for t in toks if t not in (raw_model.prosody_vocab.pad_id, raw_model.prosody_vocab.bos_id, raw_model.prosody_vocab.eos_id)]
                        prosody_targets.extend(toks)
                        prosody_target_lengths.append(len(toks))

                    phone_log_probs = phone_logits.log_softmax(2).permute(1, 0, 2)
                    prosody_log_probs = prosody_logits.log_softmax(2).permute(1, 0, 2)

                    phone_loss = phone_loss_fn(
                        phone_log_probs,
                        torch.tensor(phone_targets, dtype=torch.long, device=device),
                        input_lengths,
                        torch.tensor(phone_target_lengths, dtype=torch.long, device=device),
                    )
                    prosody_loss = prosody_loss_fn(
                        prosody_log_probs,
                        torch.tensor(prosody_targets, dtype=torch.long, device=device),
                        input_lengths,
                        torch.tensor(prosody_target_lengths, dtype=torch.long, device=device),
                    )
                else:
                    phones_in = phones[:, :-1]
                    phones_out = phones[:, 1:]
                    prosody_in = prosody[:, :-1]
                    prosody_out = prosody[:, 1:]

                    if joint_ctc:
                        phone_logits, prosody_logits, phone_ctc_logits, prosody_ctc_logits = model(src, phones_in, prosody_in)
                    else:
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

                # R-Drop: forward again with different dropout mask, minimize KL divergence
                if r_drop_alpha > 0 and not (use_ctc and not joint_ctc):
                    if joint_ctc:
                        phone_logits2, prosody_logits2, _, _ = model(src, phones_in, prosody_in)
                    else:
                        phone_logits2, prosody_logits2 = model(src, phones_in, prosody_in)

                    phone_p = F.log_softmax(phone_logits.reshape(-1, phone_logits.size(-1)), dim=-1)
                    phone_q = F.log_softmax(phone_logits2.reshape(-1, phone_logits2.size(-1)), dim=-1)
                    prosody_p = F.log_softmax(prosody_logits.reshape(-1, prosody_logits.size(-1)), dim=-1)
                    prosody_q = F.log_softmax(prosody_logits2.reshape(-1, prosody_logits2.size(-1)), dim=-1)

                    kl_phone = (F.kl_div(phone_p, phone_q.exp(), reduction="batchmean") +
                                F.kl_div(phone_q, phone_p.exp(), reduction="batchmean")) / 2
                    kl_prosody = (F.kl_div(prosody_p, prosody_q.exp(), reduction="batchmean") +
                                  F.kl_div(prosody_q, prosody_p.exp(), reduction="batchmean")) / 2

                    loss = loss + r_drop_alpha * (kl_phone + kl_prosody)

                # Add joint CTC loss
                if joint_ctc and ctc_phone_loss_fn is not None:
                    src_pad_mask = src == raw_model.src_vocab.pad_id
                    input_lengths = (~src_pad_mask).sum(dim=1)

                    phone_ctc_targets = []
                    phone_ctc_target_lengths = []
                    for i in range(phones.size(0)):
                        toks = phones[i].tolist()
                        toks = [t for t in toks if t not in (raw_model.phone_vocab.pad_id, raw_model.phone_vocab.bos_id, raw_model.phone_vocab.eos_id)]
                        phone_ctc_targets.extend(toks)
                        phone_ctc_target_lengths.append(len(toks))

                    prosody_ctc_targets = []
                    prosody_ctc_target_lengths = []
                    for i in range(prosody.size(0)):
                        toks = prosody[i].tolist()
                        toks = [t for t in toks if t not in (raw_model.prosody_vocab.pad_id, raw_model.prosody_vocab.bos_id, raw_model.prosody_vocab.eos_id)]
                        prosody_ctc_targets.extend(toks)
                        prosody_ctc_target_lengths.append(len(toks))

                    phone_ctc_log_probs = phone_ctc_logits.log_softmax(2).permute(1, 0, 2)
                    prosody_ctc_log_probs = prosody_ctc_logits.log_softmax(2).permute(1, 0, 2)

                    ctc_phone = ctc_phone_loss_fn(
                        phone_ctc_log_probs,
                        torch.tensor(phone_ctc_targets, dtype=torch.long, device=device),
                        input_lengths,
                        torch.tensor(phone_ctc_target_lengths, dtype=torch.long, device=device),
                    )
                    ctc_prosody = ctc_prosody_loss_fn(
                        prosody_ctc_log_probs,
                        torch.tensor(prosody_ctc_targets, dtype=torch.long, device=device),
                        input_lengths,
                        torch.tensor(prosody_ctc_target_lengths, dtype=torch.long, device=device),
                    )
                    loss = loss + w_ctc * (ctc_phone + ctc_prosody)

                # Knowledge Distillation: blend with pseudo-label loss
                if kd_iter is not None and kd_alpha > 0:
                    try:
                        kd_batch = next(kd_iter)
                    except StopIteration:
                        kd_iter = iter(kd_loader)
                        kd_batch = next(kd_iter)

                    kd_src = kd_batch["src"].to(device)
                    kd_phones = kd_batch["phones"].to(device)
                    kd_prosody = kd_batch["prosody"].to(device)
                    kd_phones_in = kd_phones[:, :-1]
                    kd_phones_out = kd_phones[:, 1:]
                    kd_prosody_in = kd_prosody[:, :-1]
                    kd_prosody_out = kd_prosody[:, 1:]

                    if joint_ctc:
                        kd_phone_logits, kd_prosody_logits, _, _ = model(kd_src, kd_phones_in, kd_prosody_in)
                    else:
                        kd_phone_logits, kd_prosody_logits = model(kd_src, kd_phones_in, kd_prosody_in)

                    kd_phone_loss = phone_loss_fn(
                        kd_phone_logits.reshape(-1, kd_phone_logits.size(-1)),
                        kd_phones_out.reshape(-1),
                    )
                    kd_prosody_loss = prosody_loss_fn(
                        kd_prosody_logits.reshape(-1, kd_prosody_logits.size(-1)),
                        kd_prosody_out.reshape(-1),
                    )
                    kd_loss = w_phone * kd_phone_loss + w_prosody * kd_prosody_loss
                    loss = (1.0 - kd_alpha) * loss + kd_alpha * kd_loss

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()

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

        # Validation
        val_loss = None
        if val_loader is not None and is_main_process(rank):
            eval_model = model.module if dist_enabled else model
            val_loss, val_phone, val_prosody = _validate(
                eval_model, val_loader, phone_loss_fn, prosody_loss_fn,
                w_phone, w_prosody, device, use_amp, use_ctc,
                joint_ctc=joint_ctc,
            )
            print(
                f"epoch {epoch} val_loss {val_loss:.4f} "
                f"(phone {val_phone:.4f}, prosody {val_prosody:.4f})"
            )
            if use_wandb and wandb_run:
                wandb_run.log(
                    {
                        "val/loss": val_loss,
                        "val/loss_phone": val_phone,
                        "val/loss_prosody": val_prosody,
                        "train/epoch": epoch,
                        "train/step": global_step,
                    }
                )

        if is_main_process(rank):
            state_dict = model.module.state_dict() if dist_enabled else model.state_dict()
            ckpt_data = {"model_state": state_dict, "config": config}

            # Save regular checkpoint
            ckpt_path = save_dir / save_name
            torch.save(ckpt_data, ckpt_path)
            print(f"Saved checkpoint to {ckpt_path}")

            # Save best model
            if val_loss is not None and val_loss < best_val_loss - es_min_delta:
                best_val_loss = val_loss
                es_counter = 0
                best_path = save_dir / "best_model.pt"
                torch.save(ckpt_data, best_path)
                print(f"Saved best model to {best_path} (val_loss={val_loss:.4f})")
            elif val_loss is not None:
                es_counter += 1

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

        # Early stopping check
        if es_patience > 0 and es_counter >= es_patience:
            if is_main_process(rank):
                print(f"Early stopping at epoch {epoch} (patience={es_patience})")
            break

        if max_steps and global_step >= max_steps:
            break

    if use_wandb and wandb_run:
        wandb_run.finish()

    cleanup_distributed()


if __name__ == "__main__":
    main()
