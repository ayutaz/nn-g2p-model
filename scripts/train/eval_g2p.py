#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)
# Also add scripts/data for normalize_ipa
DATA_SCRIPT_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "data")
sys.path.append(DATA_SCRIPT_DIR)

from g2p_utils import (  # noqa: E402
    G2PDataset,
    G2PModel,
    Vocab,
    beam_search_decode_with_memory,
    cleanup_distributed,
    compute_alignment_stats,
    compute_length_stratified_per,
    compute_per,
    compute_per_symbol_prosody_f1,
    compute_prosody_f1,
    compute_stress_accuracy,
    compute_wer,
    ctc_greedy_decode,
    greedy_decode,
    greedy_decode_with_memory,
    init_distributed,
    load_env,
    make_collate_fn,
    resolve_device,
)
from normalize_ipa import normalize_phones  # noqa: E402


def _load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _select_split(config: Dict[str, Any], split: str) -> str:
    data_cfg = config["data"]
    if split == "dev":
        return data_cfg["dev_tsv"]
    if split == "test":
        return data_cfg["test_tsv"]
    raise ValueError("split must be dev or test")


def _write_hyp(path: str, rows: List[Dict[str, str]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("lang\tgrapheme\tphones\tprosody_or_stress\tis_oov\n")
        for row in rows:
            f.write(
                f"{row['lang']}\t{row['grapheme']}\t{row['phones']}\t"
                f"{row['prosody_or_stress']}\t{row['is_oov']}\n"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate G2P model")
    ap.add_argument("--config", required=True, help="YAML config path")
    ap.add_argument("--checkpoint", required=True, help="Checkpoint path")
    ap.add_argument("--split", default="dev", help="dev or test")
    ap.add_argument("--tsv", default="", help="Override TSV path")
    ap.add_argument("--out", default="", help="Output hyp TSV path")
    ap.add_argument("--max-samples", type=int, default=0, help="Limit samples")
    ap.add_argument("--batch-size", type=int, default=0, help="Batch size override")
    ap.add_argument("--device", default="", help="Override device (cpu/cuda/mps)")
    ap.add_argument("--wandb", action="store_true", help="Log metrics to wandb")
    ap.add_argument("--detailed", action="store_true",
                    help="Print extended metrics (edit breakdown, confusion matrix, etc.)")
    ap.add_argument("--normalize-ipa", action="store_true",
                    help="Apply IPA normalization to ref/hyp before scoring")
    ap.add_argument("--beam-size", type=int, default=0,
                    help="Override decode.beam_size from config (0 = use config)")
    args = ap.parse_args()

    config = _load_config(args.config)
    if args.device:
        config["device"] = args.device

    load_env()

    lang = config["lang"]
    data_cfg = config["data"]
    vocab_cfg = config["vocab"]
    model_cfg = config["model"]
    decode_cfg = config.get("decode", {})

    src_vocab = Vocab.from_file(vocab_cfg["grapheme"])
    phone_vocab = Vocab.from_file(vocab_cfg["phones"])
    prosody_vocab = Vocab.from_file(vocab_cfg["prosody_or_stress"])

    use_rope = bool(model_cfg.get("rope", False))
    use_ctc = bool(model_cfg.get("ctc", False))

    eval_cfg = config.get("eval", {})
    tsv_path = args.tsv or _select_split(config, args.split)
    max_samples = int(args.max_samples or eval_cfg.get("max_samples", 0))
    dataset = G2PDataset(tsv_path, lang=lang, max_samples=max_samples)

    batch_size = int(args.batch_size or eval_cfg.get("batch_size", config.get("train", {}).get("batch_size", 1)))
    collate_fn = make_collate_fn(src_vocab, phone_vocab, prosody_vocab)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    device = resolve_device(config.get("device", "auto"))
    dist_enabled, rank, world_size, local_rank = init_distributed(device)
    if dist_enabled and device.type == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    if dist_enabled and rank != 0:
        cleanup_distributed()
        return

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

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    max_len = int(decode_cfg.get("max_len", 128))
    beam_size = int(args.beam_size or decode_cfg.get("beam_size", 1))
    length_penalty = float(decode_cfg.get("length_penalty", 1.0))
    max_len_ratio = float(decode_cfg.get("max_len_ratio", 0.0))
    repetition_penalty = float(decode_cfg.get("repetition_penalty", 1.0))

    use_wandb = False
    wandb_run = None
    if args.wandb:
        try:
            import wandb

            use_wandb = True
            wandb_run = wandb.init(
                project=f"nn-g2p-eval",
                name=f"{lang}_{args.split}",
                config={"config": config, "split": args.split},
            )
        except Exception as exc:
            print(f"wandb disabled: {exc}")

    ref_phones: List[List[str]] = []
    hyp_phones: List[List[str]] = []
    ref_prosody: List[List[str]] = []
    hyp_prosody: List[List[str]] = []
    is_oov_flags: List[str] = []
    hyp_rows: List[Dict[str, str]] = []

    # Determine blank_id for CTC decoding
    phone_blank_id = phone_vocab.blank_id if phone_vocab.blank_id is not None else phone_vocab.pad_id
    prosody_blank_id = prosody_vocab.blank_id if prosody_vocab.blank_id is not None else prosody_vocab.pad_id

    num_batches = len(loader)
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if batch_idx % 10 == 0:
                print(f"  Batch {batch_idx+1}/{num_batches}", flush=True)
            src = batch["src"].to(device)
            src_key_padding_mask = src == src_vocab.pad_id

            if use_ctc and not joint_ctc:
                phone_logits, prosody_logits = model(src)
                phone_decoded_ids = ctc_greedy_decode(phone_logits, phone_blank_id)
                prosody_decoded_ids = ctc_greedy_decode(prosody_logits, prosody_blank_id)

                for i in range(src.size(0)):
                    phone_tokens = phone_vocab.decode(phone_decoded_ids[i])
                    prosody_tokens = prosody_vocab.decode(prosody_decoded_ids[i])

                    ref_phone_tokens = phone_vocab.decode(batch["phones"][i].tolist())
                    ref_prosody_tokens = prosody_vocab.decode(batch["prosody"][i].tolist())

                    ref_phones.append(ref_phone_tokens)
                    hyp_phones.append(phone_tokens)
                    ref_prosody.append(ref_prosody_tokens)
                    hyp_prosody.append(prosody_tokens)
                    is_oov_flags.append(batch["is_oov"][i])

                    hyp_rows.append(
                        {
                            "lang": lang,
                            "grapheme": batch["grapheme"][i],
                            "phones": " ".join(phone_tokens),
                            "prosody_or_stress": " ".join(prosody_tokens),
                            "is_oov": batch["is_oov"][i],
                        }
                    )
            else:
                # Encode once, reuse memory for both phone and prosody decoding
                memory = model.encode(src, src_key_padding_mask)

                if beam_size > 1:
                    phone_pred_ids = beam_search_decode_with_memory(
                        model, memory, src_key_padding_mask,
                        phone_vocab.bos_id, phone_vocab.eos_id, max_len,
                        stream="phones", beam_size=beam_size,
                        length_penalty=length_penalty, max_len_ratio=max_len_ratio,
                    )
                    prosody_pred_ids = beam_search_decode_with_memory(
                        model, memory, src_key_padding_mask,
                        prosody_vocab.bos_id, prosody_vocab.eos_id, max_len,
                        stream="prosody", beam_size=beam_size,
                        length_penalty=length_penalty, max_len_ratio=max_len_ratio,
                    )
                else:
                    phone_pred_ids = greedy_decode_with_memory(
                        model, memory, src_key_padding_mask,
                        phone_vocab.bos_id, phone_vocab.eos_id, max_len,
                        stream="phones", max_len_ratio=max_len_ratio,
                        repetition_penalty=repetition_penalty,
                    )
                    prosody_pred_ids = greedy_decode_with_memory(
                        model, memory, src_key_padding_mask,
                        prosody_vocab.bos_id, prosody_vocab.eos_id, max_len,
                        stream="prosody", max_len_ratio=max_len_ratio,
                        repetition_penalty=repetition_penalty,
                    )

                for i in range(src.size(0)):
                    phone_tokens = phone_vocab.decode(phone_pred_ids[i].tolist())
                    prosody_tokens = prosody_vocab.decode(prosody_pred_ids[i].tolist())

                    ref_phone_tokens = batch["phones"][i].tolist()
                    ref_phone_tokens = phone_vocab.decode(ref_phone_tokens)
                    ref_prosody_tokens = batch["prosody"][i].tolist()
                    ref_prosody_tokens = prosody_vocab.decode(ref_prosody_tokens)

                    ref_phones.append(ref_phone_tokens)
                    hyp_phones.append(phone_tokens)
                    ref_prosody.append(ref_prosody_tokens)
                    hyp_prosody.append(prosody_tokens)
                    is_oov_flags.append(batch["is_oov"][i])

                    hyp_rows.append(
                        {
                            "lang": lang,
                            "grapheme": batch["grapheme"][i],
                            "phones": " ".join(phone_tokens),
                            "prosody_or_stress": " ".join(prosody_tokens),
                            "is_oov": batch["is_oov"][i],
                        }
                    )

    # Apply IPA normalization if requested
    if args.normalize_ipa:
        print("Applying IPA normalization to ref and hyp...")
        ref_phones = [normalize_phones(p) for p in ref_phones]
        hyp_phones = [normalize_phones(p) for p in hyp_phones]

    per, per_dist, per_len = compute_per(ref_phones, hyp_phones)
    print(f"PER: {per:.6f} ({per_dist}/{per_len})")

    wer, wer_errors, wer_total = compute_wer(ref_phones, hyp_phones)
    print(f"WER: {wer:.6f} ({wer_errors}/{wer_total})")

    wandb_metrics: Dict[str, float] = {"per": per, "wer": wer}

    if lang == "en":
        ser, acc = compute_stress_accuracy(ref_prosody, hyp_prosody)
        print(f"Stress Error Rate: {ser:.6f}")
        print(f"Stress Accuracy: {acc:.6f}")
        wandb_metrics.update({"stress_acc": acc, "stress_ser": ser})
    else:
        f1, precision, recall = compute_prosody_f1(ref_prosody, hyp_prosody)
        print(f"Prosody F1: {f1:.6f} (P={precision:.6f}, R={recall:.6f})")
        wandb_metrics.update({"prosody_f1": f1, "precision": precision, "recall": recall})

    # --- Detailed metrics (--detailed) ---
    if args.detailed:
        print("\n=== Detailed Metrics ===")

        # Edit operation breakdown
        align_stats = compute_alignment_stats(ref_phones, hyp_phones)
        total_ref = align_stats["total_ref_len"]
        ins = align_stats["insertions"]
        dels = align_stats["deletions"]
        subs = align_stats["substitutions"]
        print("\n--- Edit Operation Breakdown ---")
        print(f"  Insertions:    {ins:>6d} ({ins/total_ref*100:.2f}%)" if total_ref else f"  Insertions:    {ins:>6d}")
        print(f"  Deletions:     {dels:>6d} ({dels/total_ref*100:.2f}%)" if total_ref else f"  Deletions:     {dels:>6d}")
        print(f"  Substitutions: {subs:>6d} ({subs/total_ref*100:.2f}%)" if total_ref else f"  Substitutions: {subs:>6d}")
        wandb_metrics.update({
            "ins_rate": ins / total_ref if total_ref else 0,
            "del_rate": dels / total_ref if total_ref else 0,
            "sub_rate": subs / total_ref if total_ref else 0,
        })

        # OOV-stratified analysis
        iv_idx = [i for i, f in enumerate(is_oov_flags) if f == "0"]
        oov_idx = [i for i, f in enumerate(is_oov_flags) if f != "0"]
        print("\n--- OOV-Stratified Analysis ---")
        if iv_idx:
            iv_refs = [ref_phones[i] for i in iv_idx]
            iv_hyps = [hyp_phones[i] for i in iv_idx]
            iv_per, _, _ = compute_per(iv_refs, iv_hyps)
            iv_line = f"  IV  (n={len(iv_idx):>5d}): PER={iv_per:.4f}"
            if lang != "en":
                iv_pros_refs = [ref_prosody[i] for i in iv_idx]
                iv_pros_hyps = [hyp_prosody[i] for i in iv_idx]
                iv_f1, _, _ = compute_prosody_f1(iv_pros_refs, iv_pros_hyps)
                iv_line += f", Prosody F1={iv_f1:.3f}"
            print(iv_line)
            wandb_metrics["per_iv"] = iv_per
        else:
            print("  IV:  N/A (no in-vocabulary samples)")

        if oov_idx:
            oov_refs = [ref_phones[i] for i in oov_idx]
            oov_hyps = [hyp_phones[i] for i in oov_idx]
            oov_per, _, _ = compute_per(oov_refs, oov_hyps)
            oov_line = f"  OOV (n={len(oov_idx):>5d}): PER={oov_per:.4f}"
            if lang != "en":
                oov_pros_refs = [ref_prosody[i] for i in oov_idx]
                oov_pros_hyps = [hyp_prosody[i] for i in oov_idx]
                oov_f1, _, _ = compute_prosody_f1(oov_pros_refs, oov_pros_hyps)
                oov_line += f", Prosody F1={oov_f1:.3f}"
            print(oov_line)
            wandb_metrics["per_oov"] = oov_per
        else:
            print("  OOV: N/A (no out-of-vocabulary samples)")

        # Per-symbol prosody F1 (Japanese only)
        if lang != "en":
            sym_f1 = compute_per_symbol_prosody_f1(ref_prosody, hyp_prosody)
            print("\n--- Per-Symbol Prosody F1 ---")
            print(f"  {'Symbol':<8s} {'F1':<8s} {'Prec':<8s} {'Rec':<8s} {'Support':<8s}")
            for sym, (sf1, sp, sr, sup) in sym_f1.items():
                print(f"  {sym:<8s} {sf1:<8.3f} {sp:<8.3f} {sr:<8.3f} {sup:<8d}")

        # Word-length-stratified PER
        strat = compute_length_stratified_per(ref_phones, hyp_phones)
        print("\n--- Word-Length-Stratified PER ---")
        print(f"  {'Length':<10s} {'PER':<10s} {'Samples':<10s}")
        for label, s_per, _, _, n_samples in strat:
            if n_samples > 0:
                print(f"  {label:<10s} {s_per:<10.4f} {n_samples:<10d}")
            else:
                print(f"  {label:<10s} {'N/A':<10s} {n_samples:<10d}")

        # Top phone confusions
        print("\n--- Top Phone Confusions (Top 20) ---")
        for ref_p, hyp_p, cnt in align_stats["top_confusions"]:
            print(f"  {ref_p:>5s} -> {hyp_p:<5s} : {cnt}")

    if args.out:
        out_path = args.out
    else:
        out_path = os.path.join("outputs", f"{lang}_hyp_{args.split}.tsv")
    _write_hyp(out_path, hyp_rows)
    print(f"Wrote hypotheses to {out_path}")

    if use_wandb and wandb_run:
        wandb_run.log(wandb_metrics)
        wandb_run.finish()

    cleanup_distributed()


if __name__ == "__main__":
    main()
