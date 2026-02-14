#!/usr/bin/env python3
"""
Self-labeling: Generate pseudo-labels using the G2P model itself.

Uses 3-decode agreement filtering: greedy, beam search, and CTC must all
produce the same phoneme sequence for the label to be accepted. This ensures
only high-confidence predictions are used for self-training.

Usage:
    python scripts/data/generate_self_labels.py \
        --model-config configs/train/ja_m7.yaml \
        --checkpoint checkpoints/ja_m7/best_model.pt \
        --text-file data/pretrain/ja_wiki_words_clean.txt \
        --output data/train/ja_self_labels.tsv \
        --min-agreement 3
"""
import argparse
import csv
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "train")
sys.path.append(TRAIN_DIR)

from g2p_utils import (  # noqa: E402
    G2PModel,
    Vocab,
    beam_search_decode_with_memory,
    ctc_greedy_decode,
    greedy_decode_with_memory,
    load_env,
    resolve_device,
    set_seed,
    tokenize_grapheme,
)


def _load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_words(text_file: str, max_samples: int = 0) -> List[str]:
    """Load words from a plain text file (one word per line)."""
    words = []
    with open(text_file, "r", encoding="utf-8") as f:
        for line in f:
            word = line.strip()
            if word:
                words.append(word)
                if max_samples and len(words) >= max_samples:
                    break
    return words


def decode_batch(
    model: G2PModel,
    src: torch.Tensor,
    src_key_padding_mask: torch.Tensor,
    phone_vocab: Vocab,
    prosody_vocab: Vocab,
    decode_cfg: Dict[str, Any],
    device: torch.device,
) -> Tuple[List[List[str]], List[List[str]], List[List[str]], List[List[str]], List[List[str]], List[List[str]]]:
    """Run greedy, beam, and CTC decoding on a batch.

    Returns (greedy_phones, greedy_prosody, beam_phones, beam_prosody, ctc_phones, ctc_prosody).
    """
    max_len = int(decode_cfg.get("max_len", 128))
    beam_size = int(decode_cfg.get("beam_size", 5))
    length_penalty = float(decode_cfg.get("length_penalty", 1.0))
    max_len_ratio = float(decode_cfg.get("max_len_ratio", 3.0))

    memory = model.encode(src, src_key_padding_mask)

    # 1. Greedy decode
    greedy_phone_ids = greedy_decode_with_memory(
        model, memory, src_key_padding_mask,
        phone_vocab.bos_id, phone_vocab.eos_id, max_len,
        stream="phones", max_len_ratio=max_len_ratio,
    )
    greedy_prosody_ids = greedy_decode_with_memory(
        model, memory, src_key_padding_mask,
        prosody_vocab.bos_id, prosody_vocab.eos_id, max_len,
        stream="prosody", max_len_ratio=max_len_ratio,
    )

    # 2. Beam search decode
    beam_phone_ids = beam_search_decode_with_memory(
        model, memory, src_key_padding_mask,
        phone_vocab.bos_id, phone_vocab.eos_id, max_len,
        stream="phones", beam_size=beam_size,
        length_penalty=length_penalty, max_len_ratio=max_len_ratio,
    )
    beam_prosody_ids = beam_search_decode_with_memory(
        model, memory, src_key_padding_mask,
        prosody_vocab.bos_id, prosody_vocab.eos_id, max_len,
        stream="prosody", beam_size=beam_size,
        length_penalty=length_penalty, max_len_ratio=max_len_ratio,
    )

    # 3. CTC decode (if model has joint_ctc)
    ctc_phones_list: List[List[str]] = []
    ctc_prosody_list: List[List[str]] = []
    if model.joint_ctc:
        phone_ctc_logits = model.phone_ctc_head(memory)
        prosody_ctc_logits = model.prosody_ctc_head(memory)
        phone_blank_id = phone_vocab.blank_id if phone_vocab.blank_id is not None else phone_vocab.pad_id
        prosody_blank_id = prosody_vocab.blank_id if prosody_vocab.blank_id is not None else prosody_vocab.pad_id
        phone_ctc_decoded = ctc_greedy_decode(phone_ctc_logits, phone_blank_id)
        prosody_ctc_decoded = ctc_greedy_decode(prosody_ctc_logits, prosody_blank_id)
        for ids in phone_ctc_decoded:
            ctc_phones_list.append(phone_vocab.decode(ids))
        for ids in prosody_ctc_decoded:
            ctc_prosody_list.append(prosody_vocab.decode(ids))
    else:
        # No CTC available - use empty lists
        for _ in range(src.size(0)):
            ctc_phones_list.append([])
            ctc_prosody_list.append([])

    # Convert greedy/beam to token lists
    greedy_phones_list: List[List[str]] = []
    greedy_prosody_list: List[List[str]] = []
    beam_phones_list: List[List[str]] = []
    beam_prosody_list: List[List[str]] = []

    for i in range(src.size(0)):
        greedy_phones_list.append(phone_vocab.decode(greedy_phone_ids[i].tolist()))
        greedy_prosody_list.append(prosody_vocab.decode(greedy_prosody_ids[i].tolist()))
        beam_phones_list.append(phone_vocab.decode(beam_phone_ids[i].tolist()))
        beam_prosody_list.append(prosody_vocab.decode(beam_prosody_ids[i].tolist()))

    return (greedy_phones_list, greedy_prosody_list,
            beam_phones_list, beam_prosody_list,
            ctc_phones_list, ctc_prosody_list)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate self-labels with 3-decode agreement filter")
    ap.add_argument("--model-config", required=True, help="YAML config path")
    ap.add_argument("--checkpoint", required=True, help="Model checkpoint path")
    ap.add_argument("--text-file", required=True, help="Plain text file (one word per line)")
    ap.add_argument("--output", required=True, help="Output TSV path")
    ap.add_argument("--lang", default="ja", help="Language code")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--min-agreement", type=int, default=3,
                    help="Minimum decode methods that must agree (2=greedy+beam, 3=all)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    load_env()
    set_seed(42)

    config = _load_config(args.model_config)
    vocab_cfg = config["vocab"]
    model_cfg = config["model"]
    decode_cfg = config.get("decode", {})

    src_vocab = Vocab.from_file(vocab_cfg["grapheme"])
    phone_vocab = Vocab.from_file(vocab_cfg["phones"])
    prosody_vocab = Vocab.from_file(vocab_cfg["prosody_or_stress"])

    device = resolve_device(args.device)
    print(f"Device: {device}")

    # Build model
    model = G2PModel(
        src_vocab, phone_vocab, prosody_vocab,
        d_model=int(model_cfg.get("d_model", 384)),
        nhead=int(model_cfg.get("nhead", 6)),
        num_encoder_layers=int(model_cfg.get("num_encoder_layers", 6)),
        num_decoder_layers=int(model_cfg.get("num_decoder_layers", 4)),
        dim_feedforward=int(model_cfg.get("dim_feedforward", 1536)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        norm_first=bool(model_cfg.get("norm_first", True)),
        shared_decoder=bool(model_cfg.get("shared_decoder", False)),
        conformer=bool(model_cfg.get("conformer", False)),
        conformer_kernel=int(model_cfg.get("conformer_kernel", 31)),
        joint_ctc=bool(model_cfg.get("joint_ctc", False)),
    ).to(device)

    print(f"Loading checkpoint from {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    has_ctc = model.joint_ctc
    if not has_ctc and args.min_agreement >= 3:
        print("Warning: Model has no CTC head. Max agreement is 2 (greedy + beam).")
        args.min_agreement = min(args.min_agreement, 2)

    # Load words
    words = load_words(args.text_file, max_samples=args.max_samples)
    print(f"Loaded {len(words):,} words")

    # Process in batches
    results = []
    total_decoded = 0
    total_agreed = 0

    for start in range(0, len(words), args.batch_size):
        batch_words = words[start:start + args.batch_size]

        # Tokenize and pad
        src_tokens_list = [tokenize_grapheme(args.lang, w) for w in batch_words]
        src_ids_list = [src_vocab.encode(tokens) for tokens in src_tokens_list]
        max_src_len = max(len(ids) for ids in src_ids_list)
        src = torch.full((len(batch_words), max_src_len), src_vocab.pad_id, dtype=torch.long, device=device)
        for i, ids in enumerate(src_ids_list):
            src[i, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        src_key_padding_mask = src == src_vocab.pad_id

        with torch.no_grad():
            (greedy_phones, greedy_prosody,
             beam_phones, beam_prosody,
             ctc_phones, ctc_prosody) = decode_batch(
                model, src, src_key_padding_mask,
                phone_vocab, prosody_vocab, decode_cfg, device,
            )

        for i, word in enumerate(batch_words):
            total_decoded += 1
            agreement = 0

            gp = greedy_phones[i]
            bp = beam_phones[i]

            # Check phone agreement
            if gp == bp:
                agreement = 2
                if has_ctc and ctc_phones[i] == gp:
                    agreement = 3

            if agreement >= args.min_agreement and len(gp) > 0:
                # Use greedy prosody (or beam if they agree)
                gpr = greedy_prosody[i]
                total_agreed += 1
                results.append({
                    "grapheme": word,
                    "phones": " ".join(gp),
                    "prosody": " ".join(gpr),
                })

        if (start // args.batch_size) % 10 == 0:
            print(
                f"  Processed {min(start + args.batch_size, len(words)):,}/{len(words):,} "
                f"(accepted: {total_agreed:,}/{total_decoded:,} = {total_agreed/max(total_decoded,1)*100:.1f}%)",
                flush=True,
            )

    # Write TSV
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["lang", "grapheme", "phones", "prosody_or_stress", "is_oov"])
        for r in results:
            writer.writerow([args.lang, r["grapheme"], r["phones"], r["prosody"], "0"])

    print(f"\nSelf-labeling complete:")
    print(f"  Total words: {total_decoded:,}")
    print(f"  Accepted ({args.min_agreement}-decode agreement): {total_agreed:,} ({total_agreed/max(total_decoded,1)*100:.1f}%)")
    print(f"  Saved to: {args.output}")


if __name__ == "__main__":
    main()
