#!/usr/bin/env python3
"""
Benchmark multiple ByT5-based G2P models against M7 on WikiPron Japanese.

Evaluates all models on the same 26,251-word WikiPron test set with identical
IPA normalization, producing PER, WER, inference speed, and confusion analysis.

Supported models:
  - charsiu:    CharsiuG2P (ByT5-small, 300M params, 100 languages)
  - fdemelo-8l: fdemelo ByT5-tiny 8-layer (7.28M params, IPA-CHILDES)
  - fdemelo-12l: fdemelo mByT5 12-layer (12M params, IPA-CHILDES + espeak)
  - m7:         Our M7 model (Conformer enc-dec, 22M params)

Usage:
    uv run python scripts/eval/benchmark_charsiug2p.py --models all [--device cuda] [--batch-size 64]
    uv run python scripts/eval/benchmark_charsiug2p.py --models charsiu fdemelo-8l --detailed
"""

import argparse
import os
import sys
import time
import unicodedata
from typing import Dict, List, Optional, Tuple

import torch

# Add paths for local modules
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "train")
DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "data")
sys.path.append(TRAIN_DIR)
sys.path.append(DATA_DIR)

from convert_wikipron import IPA_TO_PHONE, convert_ipa_to_phones  # noqa: E402
from g2p_utils import (  # noqa: E402
    compute_alignment_stats,
    compute_per,
    compute_wer,
)
from normalize_ipa import normalize_phones  # noqa: E402

# ---------------------------------------------------------------------------
# Model configuration registry
# ---------------------------------------------------------------------------

MODEL_CONFIGS = {
    "charsiu": {
        "name": "CharsiuG2P",
        "model_id": "charsiu/g2p_multilingual_byT5_small_100",
        "lang_tag": "<jpn>",
        "params": "300M",
    },
    "fdemelo-8l": {
        "name": "fdemelo-8l",
        "model_id": "fdemelo/g2p-multilingual-byt5-tiny-8l-ipa-childes",
        "lang_tag": "<ja>",
        "params": "7.28M",
        "note": "Trained on romanized Japanese only (IPA-CHILDES)",
    },
    "fdemelo-12l": {
        "name": "fdemelo-12l",
        "model_id": "fdemelo/g2p-mbyt5-12l-ipa-childes-espeak",
        "lang_tag": "<ja>",
        "params": "12M",
        "note": "Trained on romanized Japanese only (IPA-CHILDES + espeak)",
    },
}

BYT5_MODEL_KEYS = list(MODEL_CONFIGS.keys())
ALL_MODEL_KEYS = BYT5_MODEL_KEYS + ["m7"]


# ---------------------------------------------------------------------------
# IPA segmentation for continuous ByT5 output
# ---------------------------------------------------------------------------


def segment_ipa(ipa_str: str) -> List[str]:
    """Segment continuous IPA string into individual phone tokens.

    Handles combining diacritics, modifier letters, tie bars, and
    known affricate pairs that lack tie bars (ts, dz, etc.).
    """
    ipa_str = unicodedata.normalize("NFC", ipa_str)
    result: List[str] = []
    chars = list(ipa_str)
    n = len(chars)
    i = 0

    MODIFIERS = {"\u02b2", "\u02b7", "\u02d0", "\u02b0", "\u1d5d", "\u207f"}
    TIE_BARS = {"\u0361", "\u035c"}

    while i < n:
        ch = chars[i]
        phone = ch
        i += 1

        # Consume following combining marks, modifiers, and tie bars
        while i < n:
            next_ch = chars[i]
            cat = unicodedata.category(next_ch)

            if cat.startswith("M"):  # Combining mark
                phone += next_ch
                i += 1
            elif next_ch in MODIFIERS:
                phone += next_ch
                i += 1
            elif next_ch in TIE_BARS:
                phone += next_ch
                i += 1
                if i < n:  # Consume the next base character after tie bar
                    phone += chars[i]
                    i += 1
            else:
                break

        result.append(phone)

    # Post-process: merge known affricate pairs lacking tie bars
    merged: List[str] = []
    j = 0
    while j < len(result):
        if j + 1 < len(result):
            pair = result[j] + result[j + 1]
            normalized_pair = unicodedata.normalize("NFC", pair)
            if normalized_pair in IPA_TO_PHONE or pair in (
                "t\u0255",
                "d\u0291",
                "ts",
                "dz",
            ):
                merged.append(pair)
                j += 2
                continue
        merged.append(result[j])
        j += 1

    return merged


def ipa_to_model_phones(ipa_str: str) -> List[str]:
    """Convert continuous IPA output from any ByT5 model to normalized model phone list.

    Pipeline: continuous IPA -> segment -> expand consonant gemination
              -> space-separated -> convert_ipa_to_phones -> normalize_phones
    """
    # Segment continuous IPA into individual phones
    ipa_phones = segment_ipa(ipa_str)

    # Expand consonant gemination: Cː -> C C (normalize_phones will convert CC -> Q C)
    VOWELS = {
        "a",
        "i",
        "u",
        "e",
        "o",
        "\u026f",
        "\u0268",
        "a\u0320",
        "e\u031e",
        "o\u031e",
        "\u026f\u031f\u1d5d",
    }
    expanded: List[str] = []
    for phone in ipa_phones:
        if phone.endswith("\u02d0"):
            base = phone[:-1]
            base_stripped = unicodedata.normalize("NFC", base)
            if base_stripped not in VOWELS and len(base_stripped) <= 2:
                # Consonant gemination: kː -> k k
                expanded.append(base)
                expanded.append(base)
                continue
        expanded.append(phone)

    # Re-join as space-separated string for convert_ipa_to_phones
    ipa_spaced = " ".join(expanded)
    # Convert to model phone set
    model_phones_str = convert_ipa_to_phones(ipa_spaced)
    # Split and normalize
    model_phones = model_phones_str.split()
    normalized = normalize_phones(model_phones)
    return normalized


# Keep old name as alias for backward compatibility during transition
charsiu_ipa_to_model_phones = ipa_to_model_phones


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_wikipron_converted(tsv_path: str) -> List[Tuple[str, List[str]]]:
    """Load converted WikiPron TSV, returning (grapheme, phones) pairs."""
    entries: List[Tuple[str, List[str]]] = []
    with open(tsv_path, "r", encoding="utf-8") as f:
        header = f.readline()  # skip header
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            grapheme = parts[1]
            phones = parts[2].split()
            entries.append((grapheme, phones))
    return entries


# ---------------------------------------------------------------------------
# Generic ByT5 inference
# ---------------------------------------------------------------------------


def run_byt5_inference(
    graphemes: List[str],
    device: torch.device,
    model_id: str,
    lang_tag: str,
    batch_size: int = 64,
) -> Tuple[List[str], float]:
    """Run ByT5-based G2P inference on a list of graphemes.

    Args:
        graphemes: List of input graphemes.
        device: Torch device.
        model_id: HuggingFace model identifier.
        lang_tag: Language tag prefix (e.g. "<jpn>", "<ja>").
        batch_size: Batch size for inference.

    Returns:
        (list of raw IPA outputs, total inference time in seconds)
    """
    from transformers import AutoTokenizer, T5ForConditionalGeneration

    print(f"Loading model: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = T5ForConditionalGeneration.from_pretrained(model_id)
    model = model.to(device)
    model.eval()

    # Prepare inputs with language tag
    inputs_text = [f"{lang_tag}: {g}" for g in graphemes]

    outputs: List[str] = []
    total_time = 0.0

    num_batches = (len(inputs_text) + batch_size - 1) // batch_size
    print(f"Running inference: {len(inputs_text)} words, {num_batches} batches")

    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(inputs_text))
        batch_texts = inputs_text[start:end]

        encoded = tokenizer(
            batch_texts, return_tensors="pt", padding=True, truncation=True
        ).to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=128,
                num_beams=1,  # greedy decoding for fair comparison
                do_sample=False,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        total_time += t1 - t0

        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        outputs.extend(decoded)

        if (batch_idx + 1) % 50 == 0 or batch_idx == num_batches - 1:
            elapsed = total_time
            wps = (start + len(batch_texts)) / elapsed if elapsed > 0 else 0
            print(
                f"  Batch {batch_idx+1}/{num_batches} "
                f"({elapsed:.1f}s, {wps:.0f} words/sec)",
                flush=True,
            )

    # Free GPU memory
    del model, tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return outputs, total_time


def evaluate_byt5_model(
    model_key: str,
    graphemes: List[str],
    ref_phones: List[List[str]],
    device: torch.device,
    batch_size: int = 64,
    detailed: bool = False,
) -> Dict:
    """Evaluate a single ByT5 model and return results dict.

    Returns dict with keys: name, params, per, wer, time, wps, hyp_phones, raw_outputs
    """
    cfg = MODEL_CONFIGS[model_key]
    name = cfg["name"]
    model_id = cfg["model_id"]
    lang_tag = cfg["lang_tag"]
    params = cfg["params"]

    print(f"\n{'=' * 70}")
    print(f"{name} Evaluation ({model_id})")
    if "note" in cfg:
        print(f"  Note: {cfg['note']}")
    print("=" * 70)

    raw_outputs, infer_time = run_byt5_inference(
        graphemes, device, model_id, lang_tag, batch_size=batch_size
    )

    # Convert IPA output to normalized model phones
    hyp_phones: List[List[str]] = []
    conversion_errors = 0
    for i, (grapheme, raw_ipa) in enumerate(zip(graphemes, raw_outputs)):
        try:
            phones = ipa_to_model_phones(raw_ipa)
            hyp_phones.append(phones)
        except Exception as e:
            if conversion_errors < 5:
                print(f"  Conversion error for '{grapheme}': {e}")
            conversion_errors += 1
            hyp_phones.append([])  # empty fallback

    if conversion_errors:
        print(f"  Total conversion errors: {conversion_errors}")

    # Compute metrics
    per, dist, ref_len = compute_per(ref_phones, hyp_phones)
    wer, wer_err, wer_total = compute_wer(ref_phones, hyp_phones)
    wps = len(graphemes) / infer_time if infer_time > 0 else 0

    print(f"\n{name} Results:")
    print(f"  PER: {per:.4f} ({per*100:.2f}%) [{dist}/{ref_len}]")
    print(f"  WER: {wer:.4f} ({wer*100:.2f}%) [{wer_err}/{wer_total}]")
    print(f"  Inference time: {infer_time:.1f}s ({wps:.0f} words/sec)")

    # Detailed analysis
    if detailed:
        print(f"\n{'=' * 70}")
        print(f"{name} Detailed Analysis")
        print("=" * 70)

        align_stats = compute_alignment_stats(ref_phones, hyp_phones)
        total_ref = align_stats["total_ref_len"]
        ins = align_stats["insertions"]
        dels = align_stats["deletions"]
        subs = align_stats["substitutions"]
        print("\n--- Edit Operation Breakdown ---")
        print(f"  Insertions:    {ins:>6d} ({ins/total_ref*100:.2f}%)")
        print(f"  Deletions:     {dels:>6d} ({dels/total_ref*100:.2f}%)")
        print(f"  Substitutions: {subs:>6d} ({subs/total_ref*100:.2f}%)")

        print("\n--- Top Phone Confusions (Top 30) ---")
        align_stats = compute_alignment_stats(ref_phones, hyp_phones, top_n=30)
        for ref_p, hyp_p, cnt in align_stats["top_confusions"]:
            print(f"  {ref_p:>5s} -> {hyp_p:<5s} : {cnt}")

        # Show some example predictions
        print("\n--- Sample Predictions (first 20 errors) ---")
        shown = 0
        for i, (grapheme, ref, hyp) in enumerate(
            zip(graphemes, ref_phones, hyp_phones)
        ):
            if ref != hyp and shown < 20:
                print(f"  {grapheme}")
                print(f"    ref: {' '.join(ref)}")
                print(f"    hyp: {' '.join(hyp)}")
                print(f"    raw: {raw_outputs[i]}")
                shown += 1

    return {
        "name": name,
        "params": params,
        "per": per,
        "wer": wer,
        "time": infer_time,
        "wps": wps,
        "hyp_phones": hyp_phones,
        "raw_outputs": raw_outputs,
    }


# ---------------------------------------------------------------------------
# M7 inference (reuse eval_g2p logic)
# ---------------------------------------------------------------------------


def run_m7_inference(
    tsv_path: str,
    config_path: str,
    checkpoint_path: str,
    device: torch.device,
) -> Tuple[List[List[str]], List[List[str]], float]:
    """Run M7 inference, returning (ref_phones, hyp_phones, inference_time).

    Both ref and hyp are IPA-normalized.
    """
    import yaml

    from g2p_utils import (
        G2PDataset,
        G2PModel,
        Vocab,
        greedy_decode_with_memory,
        make_collate_fn,
    )

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    vocab_cfg = config["vocab"]
    model_cfg = config["model"]
    decode_cfg = config.get("decode", {})

    src_vocab = Vocab.from_file(vocab_cfg["grapheme"])
    phone_vocab = Vocab.from_file(vocab_cfg["phones"])
    prosody_vocab = Vocab.from_file(vocab_cfg["prosody_or_stress"])

    dataset = G2PDataset(tsv_path, lang="ja", max_samples=0)
    collate_fn = make_collate_fn(src_vocab, phone_vocab, prosody_vocab)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=128, shuffle=False, collate_fn=collate_fn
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
        use_rope=bool(model_cfg.get("rope", False)),
        use_ctc=bool(model_cfg.get("ctc", False)),
        norm_first=bool(model_cfg.get("norm_first", False)),
        shared_decoder=bool(model_cfg.get("shared_decoder", False)),
        conformer=bool(model_cfg.get("conformer", False)),
        conformer_kernel=int(model_cfg.get("conformer_kernel", 31)),
        joint_ctc=bool(model_cfg.get("joint_ctc", False)),
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    max_len = int(decode_cfg.get("max_len", 128))
    max_len_ratio = float(decode_cfg.get("max_len_ratio", 0.0))
    repetition_penalty = float(decode_cfg.get("repetition_penalty", 1.0))

    ref_phones: List[List[str]] = []
    hyp_phones: List[List[str]] = []
    total_time = 0.0

    num_batches = len(loader)
    print(f"Running M7 inference: {len(dataset)} words, {num_batches} batches")

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            src = batch["src"].to(device)
            src_key_padding_mask = src == src_vocab.pad_id
            memory = model.encode(src, src_key_padding_mask)

            t0 = time.perf_counter()
            phone_pred_ids = greedy_decode_with_memory(
                model,
                memory,
                src_key_padding_mask,
                phone_vocab.bos_id,
                phone_vocab.eos_id,
                max_len,
                stream="phones",
                max_len_ratio=max_len_ratio,
                repetition_penalty=repetition_penalty,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            total_time += t1 - t0

            for i in range(src.size(0)):
                phone_tokens = phone_vocab.decode(phone_pred_ids[i].tolist())
                ref_phone_tokens = phone_vocab.decode(batch["phones"][i].tolist())
                ref_phones.append(ref_phone_tokens)
                hyp_phones.append(phone_tokens)

            if (batch_idx + 1) % 50 == 0 or batch_idx == num_batches - 1:
                print(
                    f"  Batch {batch_idx+1}/{num_batches} ({total_time:.1f}s)",
                    flush=True,
                )

    # Normalize both
    ref_phones = [normalize_phones(p) for p in ref_phones]
    hyp_phones = [normalize_phones(p) for p in hyp_phones]

    return ref_phones, hyp_phones, total_time


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark G2P models on WikiPron Japanese"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        choices=ALL_MODEL_KEYS + ["all"],
        help="Models to evaluate (default: all)",
    )
    parser.add_argument(
        "--device", default="auto", help="Device: cpu, cuda, auto (default: auto)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Batch size for ByT5 models"
    )
    parser.add_argument(
        "--m7-config",
        default="configs/train/ja_m7.yaml",
        help="M7 config path",
    )
    parser.add_argument(
        "--m7-checkpoint",
        default="checkpoints/ja_m7/best_model.pt",
        help="M7 checkpoint path",
    )
    parser.add_argument(
        "--wikipron-converted",
        default="data/eval/ja_wikipron_converted.tsv",
        help="Converted WikiPron TSV (reference)",
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Print detailed confusion analysis for each model",
    )
    # Keep --skip-m7 for backward compatibility
    parser.add_argument(
        "--skip-m7",
        action="store_true",
        help="(Deprecated) Skip M7 inference. Use --models without m7 instead.",
    )
    args = parser.parse_args()

    # Resolve model list
    if "all" in args.models:
        selected_models = list(ALL_MODEL_KEYS)
    else:
        selected_models = list(args.models)

    # Handle deprecated --skip-m7
    if args.skip_m7 and "m7" in selected_models:
        selected_models.remove("m7")

    # Resolve device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")
    print(f"Models to evaluate: {', '.join(selected_models)}")

    # Load reference data
    print(f"\nLoading reference: {args.wikipron_converted}")
    entries = load_wikipron_converted(args.wikipron_converted)
    graphemes = [g for g, _ in entries]
    ref_phones_raw = [p for _, p in entries]
    print(f"  {len(entries)} words loaded")

    # Normalize reference phones
    ref_phones = [normalize_phones(p) for p in ref_phones_raw]

    # -----------------------------------------------------------------------
    # Evaluate each ByT5 model
    # -----------------------------------------------------------------------
    results: List[Dict] = []

    for model_key in selected_models:
        if model_key == "m7":
            continue  # M7 handled separately below
        result = evaluate_byt5_model(
            model_key,
            graphemes,
            ref_phones,
            device,
            batch_size=args.batch_size,
            detailed=args.detailed,
        )
        results.append(result)

    # -----------------------------------------------------------------------
    # M7 evaluation
    # -----------------------------------------------------------------------
    if "m7" in selected_models:
        print(f"\n{'=' * 70}")
        print("M7 Evaluation")
        print("=" * 70)

        m7_ref, m7_hyp_phones, m7_time = run_m7_inference(
            args.wikipron_converted, args.m7_config, args.m7_checkpoint, device
        )
        m7_per, m7_dist, m7_len = compute_per(m7_ref, m7_hyp_phones)
        m7_wer, m7_wer_err, m7_wer_total = compute_wer(m7_ref, m7_hyp_phones)
        m7_wps = len(graphemes) / m7_time if m7_time > 0 else 0

        print(f"\nM7 Results:")
        print(
            f"  PER: {m7_per:.4f} ({m7_per*100:.2f}%) [{m7_dist}/{m7_len}]"
        )
        print(
            f"  WER: {m7_wer:.4f} ({m7_wer*100:.2f}%) [{m7_wer_err}/{m7_wer_total}]"
        )
        print(f"  Inference time: {m7_time:.1f}s ({m7_wps:.0f} words/sec)")

        results.append(
            {
                "name": "M7 (beam=1)",
                "params": "22M",
                "per": m7_per,
                "wer": m7_wer,
                "time": m7_time,
                "wps": m7_wps,
            }
        )

    # -----------------------------------------------------------------------
    # Unified comparison table (sorted by PER ascending)
    # -----------------------------------------------------------------------
    results.sort(key=lambda r: r["per"])

    print(f"\n{'=' * 70}")
    print(
        f"G2P Model Benchmark (WikiPron Japanese, {len(graphemes):,} words, beam=1)"
    )
    print("=" * 70)

    header = (
        f"{'Model':<22s} | {'Params':>8s} | {'PER':>8s} | "
        f"{'WER':>8s} | {'Time':>8s} | {'Words/s':>8s}"
    )
    sep = "-" * len(header)
    print(header)
    print(sep)

    for r in results:
        print(
            f"{r['name']:<22s} | {r['params']:>8s} | {r['per']*100:>7.2f}% | "
            f"{r['wer']*100:>7.2f}% | {r['time']:>7.1f}s | {r['wps']:>8.0f}"
        )

    print(sep)
    print(
        "Note: fdemelo models were trained on romanized Japanese only (IPA-CHILDES)."
    )
    print(
        "      WikiPron kana input is out-of-distribution for these models."
    )


if __name__ == "__main__":
    main()
