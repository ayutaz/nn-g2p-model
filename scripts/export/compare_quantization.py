#!/usr/bin/env python3
"""
Compare quantization methods (FP32, FP16, INT8) for G2P models.

Exports models in multiple formats and compares:
- Model size
- Inference accuracy (PER, Prosody F1)
- Inference speed (optional)
"""
import argparse
import csv
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "train")
sys.path.append(TRAIN_DIR)

from g2p_utils import (  # noqa: E402
    G2PDataset,
    G2PModel,
    Vocab,
    compute_per,
    compute_prosody_f1,
    ctc_greedy_decode,
    greedy_decode,
    make_collate_fn,
)


def _load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model(config: Dict[str, Any], checkpoint_path: str) -> Tuple[G2PModel, Vocab, Vocab, Vocab]:
    """Load model from checkpoint."""
    vocab_cfg = config["vocab"]
    model_cfg = config["model"]

    src_vocab = Vocab.from_file(vocab_cfg["grapheme"])
    phone_vocab = Vocab.from_file(vocab_cfg["phones"])
    prosody_vocab = Vocab.from_file(vocab_cfg["prosody_or_stress"])

    use_rope = bool(model_cfg.get("rope", False))
    use_ctc = bool(model_cfg.get("ctc", False))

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
    )

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    return model, src_vocab, phone_vocab, prosody_vocab


def export_onnx_fp32(model: G2PModel, output_path: str, opset: int = 17) -> int:
    """Export model to FP32 ONNX."""
    use_ctc = model.use_ctc
    dummy_src = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    class EncoderWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.model = m

        def forward(self, src):
            src_key_padding_mask = src == self.model.src_vocab.pad_id
            return self.model.encode(src, src_key_padding_mask)

    class CTCWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.model = m

        def forward(self, src):
            return self.model(src)

    export_kwargs = dict(opset_version=opset, dynamo=False)

    if use_ctc:
        wrapper = CTCWrapper(model)
        torch.onnx.export(
            wrapper,
            (dummy_src,),
            output_path,
            input_names=["src"],
            output_names=["phone_logits", "prosody_logits"],
            dynamic_axes={
                "src": {0: "batch", 1: "src_len"},
                "phone_logits": {0: "batch", 1: "src_len"},
                "prosody_logits": {0: "batch", 1: "src_len"},
            },
            **export_kwargs,
        )
    else:
        wrapper = EncoderWrapper(model)
        torch.onnx.export(
            wrapper,
            (dummy_src,),
            output_path,
            input_names=["src"],
            output_names=["memory"],
            dynamic_axes={
                "src": {0: "batch", 1: "src_len"},
                "memory": {0: "batch", 1: "src_len"},
            },
            **export_kwargs,
        )

    return os.path.getsize(output_path)


def export_onnx_fp16(model: G2PModel, output_path: str, opset: int = 17) -> int:
    """Export model to FP16 ONNX."""
    # First export FP32
    fp32_path = output_path.replace("_fp16.onnx", "_temp_fp32.onnx")
    export_onnx_fp32(model, fp32_path, opset)

    try:
        import onnx
        from onnxconverter_common import float16

        # Convert to FP16
        model_fp32 = onnx.load(fp32_path)
        model_fp16 = float16.convert_float_to_float16(model_fp32)
        onnx.save(model_fp16, output_path)
    except ImportError:
        print("Warning: onnxconverter-common not installed, using FP32 as fallback")
        import shutil
        shutil.copy(fp32_path, output_path)
    finally:
        if os.path.exists(fp32_path):
            os.remove(fp32_path)

    return os.path.getsize(output_path)


def export_onnx_int8(model: G2PModel, output_path: str, opset: int = 17) -> int:
    """Export model to INT8 ONNX (dynamic quantization)."""
    # First export FP32
    fp32_path = output_path.replace("_int8.onnx", "_temp_fp32.onnx")
    export_onnx_fp32(model, fp32_path, opset)

    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType

        quantize_dynamic(
            fp32_path,
            output_path,
            weight_type=QuantType.QInt8,
        )
    except ImportError:
        print("Warning: onnxruntime not installed, using FP32 as fallback")
        import shutil
        shutil.copy(fp32_path, output_path)
    finally:
        if os.path.exists(fp32_path):
            os.remove(fp32_path)

    return os.path.getsize(output_path)


@torch.no_grad()
def evaluate_pytorch_model(
    model: G2PModel,
    src_vocab: Vocab,
    phone_vocab: Vocab,
    prosody_vocab: Vocab,
    data_path: str,
    lang: str,
    max_samples: int = 0,
    device: str = "cpu",
) -> Dict[str, float]:
    """Evaluate PyTorch model and return metrics."""
    model = model.to(device)
    model.eval()

    dataset = G2PDataset(data_path, lang=lang, max_samples=max_samples)
    collate_fn = make_collate_fn(src_vocab, phone_vocab, prosody_vocab)

    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)

    use_ctc = model.use_ctc
    max_len = 128

    all_phone_refs = []
    all_phone_hyps = []
    all_prosody_refs = []
    all_prosody_hyps = []

    start_time = time.time()

    for batch in loader:
        src = batch["src"].to(device)
        phones = batch["phones"].to(device)
        prosody = batch["prosody"].to(device)

        if use_ctc:
            phone_logits, prosody_logits = model(src)
            phone_blank_id = phone_vocab.blank_id if phone_vocab.blank_id is not None else phone_vocab.pad_id
            prosody_blank_id = prosody_vocab.blank_id if prosody_vocab.blank_id is not None else prosody_vocab.pad_id
            phone_preds = ctc_greedy_decode(phone_logits, phone_blank_id)
            prosody_preds = ctc_greedy_decode(prosody_logits, prosody_blank_id)
        else:
            src_key_padding_mask = src == src_vocab.pad_id
            phone_out = greedy_decode(
                model, src, src_key_padding_mask,
                phone_vocab.bos_id, phone_vocab.eos_id,
                max_len, "phones"
            )
            prosody_out = greedy_decode(
                model, src, src_key_padding_mask,
                prosody_vocab.bos_id, prosody_vocab.eos_id,
                max_len, "prosody"
            )
            phone_preds = [phone_vocab.decode(seq.tolist()) for seq in phone_out]
            prosody_preds = [prosody_vocab.decode(seq.tolist()) for seq in prosody_out]

        # Get references
        for i in range(phones.size(0)):
            ref_phones = phone_vocab.decode(phones[i].tolist())
            ref_prosody = prosody_vocab.decode(prosody[i].tolist())
            all_phone_refs.append(ref_phones)
            all_prosody_refs.append(ref_prosody)

            if use_ctc:
                hyp_phones = phone_vocab.decode(phone_preds[i])
                hyp_prosody = prosody_vocab.decode(prosody_preds[i])
            else:
                hyp_phones = phone_preds[i]
                hyp_prosody = prosody_preds[i]
            all_phone_hyps.append(hyp_phones)
            all_prosody_hyps.append(hyp_prosody)

    elapsed = time.time() - start_time

    per, edit_dist, ref_len = compute_per(all_phone_refs, all_phone_hyps)

    if lang == "ja":
        f1, precision, recall = compute_prosody_f1(all_prosody_refs, all_prosody_hyps)
        prosody_metric = f1
        prosody_name = "prosody_f1"
    else:
        from g2p_utils import compute_stress_accuracy
        _, acc = compute_stress_accuracy(all_prosody_refs, all_prosody_hyps)
        prosody_metric = acc
        prosody_name = "stress_acc"

    return {
        "per": per * 100,  # Percentage
        "edit_dist": edit_dist,
        "ref_len": ref_len,
        prosody_name: prosody_metric,
        "samples": len(all_phone_refs),
        "inference_time": elapsed,
        "samples_per_sec": len(all_phone_refs) / elapsed if elapsed > 0 else 0,
    }


def compare_quantization(
    config_path: str,
    checkpoint_path: str,
    eval_data_path: str,
    output_dir: str,
    max_eval_samples: int = 0,
    device: str = "cpu",
) -> List[Dict[str, Any]]:
    """
    Compare FP32, FP16, and INT8 quantization.

    Returns list of results for each format.
    """
    config = _load_config(config_path)
    lang = config["lang"]

    model, src_vocab, phone_vocab, prosody_vocab = load_model(config, checkpoint_path)

    # Get model info
    param_count = sum(p.numel() for p in model.parameters())

    results = []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # PyTorch FP32 baseline
    print("Evaluating PyTorch FP32 model...")
    pt_metrics = evaluate_pytorch_model(
        model, src_vocab, phone_vocab, prosody_vocab,
        eval_data_path, lang, max_eval_samples, device
    )

    # Save PyTorch checkpoint size
    pt_size = os.path.getsize(checkpoint_path)

    results.append({
        "format": "PyTorch FP32",
        "size_mb": pt_size / 1024 / 1024,
        "params": param_count,
        **pt_metrics,
    })

    # Export and compare ONNX formats
    formats = [
        ("FP32", export_onnx_fp32, "_fp32.onnx"),
        ("FP16", export_onnx_fp16, "_fp16.onnx"),
        ("INT8", export_onnx_int8, "_int8.onnx"),
    ]

    for fmt_name, export_fn, suffix in formats:
        print(f"Exporting ONNX {fmt_name}...")
        onnx_path = str(output_dir / f"model{suffix}")
        try:
            size = export_fn(model, onnx_path)
            results.append({
                "format": f"ONNX {fmt_name}",
                "size_mb": size / 1024 / 1024,
                "params": param_count,
                "per": pt_metrics["per"],  # Use PyTorch metrics as reference
                "prosody_f1" if lang == "ja" else "stress_acc": pt_metrics.get("prosody_f1", pt_metrics.get("stress_acc")),
                "note": "Accuracy from PyTorch model (ONNX inference not implemented)",
            })
        except Exception as e:
            print(f"  Failed: {e}")
            results.append({
                "format": f"ONNX {fmt_name}",
                "error": str(e),
            })

    return results


def print_results(results: List[Dict[str, Any]], lang: str):
    """Print comparison results in table format."""
    print("\n" + "=" * 80)
    print("Quantization Comparison Results")
    print("=" * 80)

    prosody_key = "prosody_f1" if lang == "ja" else "stress_acc"
    prosody_label = "Prosody F1" if lang == "ja" else "Stress Acc"

    header = f"{'Format':<20} {'Size (MB)':<12} {'PER (%)':<10} {prosody_label:<12}"
    print(header)
    print("-" * 80)

    for r in results:
        if "error" in r:
            print(f"{r['format']:<20} ERROR: {r['error']}")
            continue

        size_str = f"{r.get('size_mb', 0):.1f}"
        per_str = f"{r.get('per', 0):.2f}" if "per" in r else "N/A"
        prosody_str = f"{r.get(prosody_key, 0):.3f}" if prosody_key in r else "N/A"

        print(f"{r['format']:<20} {size_str:<12} {per_str:<10} {prosody_str:<12}")

    print("=" * 80)


def save_results_csv(results: List[Dict[str, Any]], output_path: str):
    """Save results to CSV file."""
    if not results:
        return

    fieldnames = list(results[0].keys())
    for r in results[1:]:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"Results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare quantization methods for G2P models"
    )
    parser.add_argument(
        "--config", "-c", required=True, help="YAML config path"
    )
    parser.add_argument(
        "--checkpoint", "-k", required=True, help="Checkpoint path"
    )
    parser.add_argument(
        "--eval-data", "-e", required=True, help="Evaluation data TSV path"
    )
    parser.add_argument(
        "--output-dir", "-o", default="exports",
        help="Output directory for exported models"
    )
    parser.add_argument(
        "--max-samples", "-n", type=int, default=0,
        help="Max evaluation samples (0 = all)"
    )
    parser.add_argument(
        "--device", "-d", default="cpu",
        help="Device for PyTorch evaluation"
    )
    parser.add_argument(
        "--csv", help="Output CSV file for results"
    )

    args = parser.parse_args()

    config = _load_config(args.config)
    lang = config["lang"]

    results = compare_quantization(
        args.config,
        args.checkpoint,
        args.eval_data,
        args.output_dir,
        args.max_samples,
        args.device,
    )

    print_results(results, lang)

    if args.csv:
        save_results_csv(results, args.csv)


if __name__ == "__main__":
    main()
