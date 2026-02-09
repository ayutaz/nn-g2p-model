#!/usr/bin/env python3
"""
Export G2P model to ONNX format for Unity Sentis deployment.

Supports 3 export modes:
  1. Split export (recommended for Sentis): encoder.onnx, ctc_heads.onnx, decoder_step.onnx
  2. CTC-only export: single model with encoder + CTC heads
  3. Full model export: encoder only (decoder requires iterative calls from C#)

Usage:
    # Split export for Sentis (opset 15)
    python scripts/export/export_onnx.py \
        --config configs/train/ja_improved_v2.yaml \
        --checkpoint checkpoints/ja_improved_v2/best_model.pt \
        --output-dir exports/ja_improved_v2 \
        --split --opset 15

    # Single CTC model
    python scripts/export/export_onnx.py \
        --config configs/train/ja_improved_v2.yaml \
        --checkpoint checkpoints/ja_improved_v2/best_model.pt \
        --output exports/model_ctc.onnx

    # With INT8 quantization
    python scripts/export/export_onnx.py \
        --config configs/train/ja_improved_v2.yaml \
        --checkpoint checkpoints/ja_improved_v2/best_model.pt \
        --output-dir exports/ --split --quantize
"""
import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "train")
sys.path.append(TRAIN_DIR)

from g2p_utils import G2PModel, Vocab, generate_square_subsequent_mask  # noqa: E402


def _load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── ONNX Wrapper Modules ───────────────────────────────────────────────


class EncoderModule(nn.Module):
    """Encoder-only wrapper: input_ids -> memory (shared representation)."""

    def __init__(self, model: G2PModel):
        super().__init__()
        self.model = model

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        src_key_padding_mask = src == self.model.src_vocab.pad_id
        return self.model.encode(src, src_key_padding_mask)


class CTCHeadsModule(nn.Module):
    """CTC heads wrapper: memory -> phone_logits, prosody_logits."""

    def __init__(self, model: G2PModel):
        super().__init__()
        self.phone_ctc_head = model.phone_ctc_head
        self.prosody_ctc_head = model.prosody_ctc_head

    def forward(self, memory: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        phone_logits = self.phone_ctc_head(memory)
        prosody_logits = self.prosody_ctc_head(memory)
        return phone_logits, prosody_logits


class DecoderStepModule(nn.Module):
    """Single decoder step wrapper for autoregressive inference.

    Takes: memory, src_pad_mask, phone_tokens, prosody_tokens
    Returns: phone_logits (last step), prosody_logits (last step)
    """

    def __init__(self, model: G2PModel):
        super().__init__()
        self.model = model

    def forward(
        self,
        memory: torch.Tensor,
        src_pad_mask: torch.Tensor,
        phone_tokens: torch.Tensor,
        prosody_tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        phone_logits = self.model.decode_phones(phone_tokens, memory, src_pad_mask)
        prosody_logits = self.model.decode_prosody(prosody_tokens, memory, src_pad_mask)
        # Return only last step logits (for autoregressive generation)
        return phone_logits[:, -1, :], prosody_logits[:, -1, :]


class FullCTCModule(nn.Module):
    """Full CTC model: src -> phone_logits, prosody_logits (encoder + CTC heads)."""

    def __init__(self, model: G2PModel):
        super().__init__()
        self.model = model

    def forward(self, src: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        src_key_padding_mask = src == self.model.src_vocab.pad_id
        memory = self.model.encode(src, src_key_padding_mask)
        phone_logits = self.model.phone_ctc_head(memory)
        prosody_logits = self.model.prosody_ctc_head(memory)
        return phone_logits, prosody_logits


# ── Export Functions ────────────────────────────────────────────────────


def _export_onnx(
    module: nn.Module,
    dummy_inputs: tuple,
    output_path: str,
    input_names: list,
    output_names: list,
    dynamic_axes: dict,
    opset: int = 15,
) -> None:
    """Export a module to ONNX."""
    torch.onnx.export(
        module,
        dummy_inputs,
        output_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        dynamo=False,
    )
    size_mb = os.path.getsize(output_path) / 1024 / 1024
    print(f"  Exported: {output_path} ({size_mb:.1f} MB)")


def export_split(
    model: G2PModel,
    output_dir: str,
    opset: int = 15,
    validate: bool = True,
) -> Dict[str, str]:
    """Export model as 3 split ONNX files for Unity Sentis.

    Returns dict mapping component name to file path.
    """
    os.makedirs(output_dir, exist_ok=True)
    paths = {}

    dummy_src = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    d_model = model.d_model

    # 1. Encoder
    print("Exporting encoder...")
    encoder = EncoderModule(model)
    encoder.eval()
    encoder_path = os.path.join(output_dir, "encoder.onnx")
    _export_onnx(
        encoder,
        (dummy_src,),
        encoder_path,
        input_names=["src"],
        output_names=["memory"],
        dynamic_axes={
            "src": {0: "batch", 1: "src_len"},
            "memory": {0: "batch", 1: "src_len"},
        },
        opset=opset,
    )
    paths["encoder"] = encoder_path

    # 2. CTC Heads (if available)
    has_ctc = hasattr(model, "phone_ctc_head") and hasattr(model, "prosody_ctc_head")
    if has_ctc:
        print("Exporting CTC heads...")
        ctc_heads = CTCHeadsModule(model)
        ctc_heads.eval()
        dummy_memory = torch.randn(1, 5, d_model)
        ctc_path = os.path.join(output_dir, "ctc_heads.onnx")
        _export_onnx(
            ctc_heads,
            (dummy_memory,),
            ctc_path,
            input_names=["memory"],
            output_names=["phone_logits", "prosody_logits"],
            dynamic_axes={
                "memory": {0: "batch", 1: "seq_len"},
                "phone_logits": {0: "batch", 1: "seq_len"},
                "prosody_logits": {0: "batch", 1: "seq_len"},
            },
            opset=opset,
        )
        paths["ctc_heads"] = ctc_path

    # 3. Decoder Step (if model has decoder)
    has_decoder = hasattr(model, "shared_dec") or hasattr(model, "phone_decoder")
    if has_decoder:
        print("Exporting decoder step...")
        decoder_step = DecoderStepModule(model)
        decoder_step.eval()
        dummy_memory = torch.randn(1, 5, d_model)
        dummy_src_pad = torch.zeros(1, 5, dtype=torch.bool)
        dummy_phone_toks = torch.tensor([[2, 5, 8]], dtype=torch.long)  # BOS + 2 tokens
        dummy_prosody_toks = torch.tensor([[2, 4, 6]], dtype=torch.long)
        decoder_path = os.path.join(output_dir, "decoder_step.onnx")
        _export_onnx(
            decoder_step,
            (dummy_memory, dummy_src_pad, dummy_phone_toks, dummy_prosody_toks),
            decoder_path,
            input_names=["memory", "src_pad_mask", "phone_tokens", "prosody_tokens"],
            output_names=["phone_logits", "prosody_logits"],
            dynamic_axes={
                "memory": {0: "batch", 1: "src_len"},
                "src_pad_mask": {0: "batch", 1: "src_len"},
                "phone_tokens": {0: "batch", 1: "tgt_len"},
                "prosody_tokens": {0: "batch", 1: "tgt_len"},
                "phone_logits": {0: "batch"},
                "prosody_logits": {0: "batch"},
            },
            opset=opset,
        )
        paths["decoder_step"] = decoder_path

    # Validate
    if validate:
        _validate_split(model, paths, d_model)

    return paths


def _validate_split(
    model: G2PModel,
    paths: Dict[str, str],
    d_model: int,
) -> None:
    """Validate ONNX outputs against PyTorch outputs."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("  onnxruntime not installed, skipping validation")
        return

    print("Validating ONNX outputs...")
    model.eval()

    dummy_src = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)

    # Validate encoder
    with torch.no_grad():
        src_pad = dummy_src == model.src_vocab.pad_id
        pt_memory = model.encode(dummy_src, src_pad).numpy()

    sess_enc = ort.InferenceSession(paths["encoder"])
    ort_memory = sess_enc.run(None, {"src": dummy_src.numpy()})[0]
    enc_diff = np.abs(pt_memory - ort_memory).max()
    print(f"  Encoder max diff: {enc_diff:.6f} {'OK' if enc_diff < 1e-4 else 'WARN'}")

    # Validate CTC heads
    if "ctc_heads" in paths:
        with torch.no_grad():
            memory_t = torch.from_numpy(pt_memory)
            pt_phone = model.phone_ctc_head(memory_t).numpy()
            pt_prosody = model.prosody_ctc_head(memory_t).numpy()

        sess_ctc = ort.InferenceSession(paths["ctc_heads"])
        ort_phone, ort_prosody = sess_ctc.run(None, {"memory": pt_memory})
        phone_diff = np.abs(pt_phone - ort_phone).max()
        prosody_diff = np.abs(pt_prosody - ort_prosody).max()
        print(f"  CTC phone heads max diff: {phone_diff:.6f} {'OK' if phone_diff < 1e-4 else 'WARN'}")
        print(f"  CTC prosody heads max diff: {prosody_diff:.6f} {'OK' if prosody_diff < 1e-4 else 'WARN'}")

    # Validate decoder step
    if "decoder_step" in paths:
        with torch.no_grad():
            memory_t = torch.from_numpy(pt_memory)
            phone_toks = torch.tensor([[model.phone_vocab.bos_id]], dtype=torch.long)
            prosody_toks = torch.tensor([[model.prosody_vocab.bos_id]], dtype=torch.long)
            pt_phone_log = model.decode_phones(phone_toks, memory_t, src_pad)[:, -1, :].numpy()
            pt_prosody_log = model.decode_prosody(prosody_toks, memory_t, src_pad)[:, -1, :].numpy()

        sess_dec = ort.InferenceSession(paths["decoder_step"])
        ort_phone_log, ort_prosody_log = sess_dec.run(None, {
            "memory": pt_memory,
            "src_pad_mask": src_pad.numpy(),
            "phone_tokens": phone_toks.numpy(),
            "prosody_tokens": prosody_toks.numpy(),
        })
        dec_phone_diff = np.abs(pt_phone_log - ort_phone_log).max()
        dec_prosody_diff = np.abs(pt_prosody_log - ort_prosody_log).max()
        print(f"  Decoder phone max diff: {dec_phone_diff:.6f} {'OK' if dec_phone_diff < 1e-4 else 'WARN'}")
        print(f"  Decoder prosody max diff: {dec_prosody_diff:.6f} {'OK' if dec_prosody_diff < 1e-4 else 'WARN'}")


def export_single(
    model: G2PModel,
    output_path: str,
    opset: int = 15,
) -> str:
    """Export as a single ONNX model (CTC mode or encoder-only)."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    dummy_src = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)

    use_ctc = model.use_ctc or model.joint_ctc
    if use_ctc:
        wrapper = FullCTCModule(model)
        wrapper.eval()
        _export_onnx(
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
            opset=opset,
        )
    else:
        wrapper = EncoderModule(model)
        wrapper.eval()
        _export_onnx(
            wrapper,
            (dummy_src,),
            output_path,
            input_names=["src"],
            output_names=["memory"],
            dynamic_axes={
                "src": {0: "batch", 1: "src_len"},
                "memory": {0: "batch", 1: "src_len"},
            },
            opset=opset,
        )

    return output_path


def quantize_onnx(input_path: str, output_path: Optional[str] = None) -> Optional[str]:
    """Apply INT8 dynamic quantization to an ONNX model."""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError:
        print("onnxruntime not installed. Skipping quantization.")
        print("Install with: pip install onnxruntime")
        return None

    if output_path is None:
        output_path = input_path.replace(".onnx", "_int8.onnx")

    quantize_dynamic(input_path, output_path, weight_type=QuantType.QInt8)
    size_mb = os.path.getsize(output_path) / 1024 / 1024
    print(f"  Quantized: {output_path} ({size_mb:.1f} MB)")
    return output_path


# ── Main ────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(description="Export G2P model to ONNX for Unity Sentis")
    ap.add_argument("--config", required=True, help="YAML config path")
    ap.add_argument("--checkpoint", required=True, help="Checkpoint path")
    ap.add_argument("--output", default="", help="Output ONNX path (single export)")
    ap.add_argument("--output-dir", default="", help="Output directory (split export)")
    ap.add_argument("--split", action="store_true",
                    help="Split export: encoder.onnx + ctc_heads.onnx + decoder_step.onnx")
    ap.add_argument("--quantize", action="store_true", help="Apply INT8 dynamic quantization")
    ap.add_argument("--opset", type=int, default=15, help="ONNX opset version (default: 15 for Sentis)")
    ap.add_argument("--no-validate", action="store_true", help="Skip ONNX validation")
    args = ap.parse_args()

    config = _load_config(args.config)
    vocab_cfg = config["vocab"]
    model_cfg = config["model"]

    src_vocab = Vocab.from_file(vocab_cfg["grapheme"])
    phone_vocab = Vocab.from_file(vocab_cfg["phones"])
    prosody_vocab = Vocab.from_file(vocab_cfg["prosody_or_stress"])

    use_rope = bool(model_cfg.get("rope", False))
    use_ctc = bool(model_cfg.get("ctc", False))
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
    )

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")
    print(f"Model config: norm_first={norm_first}, shared_decoder={shared_decoder}, "
          f"conformer={conformer}, joint_ctc={joint_ctc}")

    if args.split:
        output_dir = args.output_dir or str(Path(args.checkpoint).parent / "onnx")
        paths = export_split(
            model, output_dir,
            opset=args.opset,
            validate=not args.no_validate,
        )

        if args.quantize:
            print("Quantizing ONNX models...")
            for name, path in paths.items():
                quantize_onnx(path)

        print(f"\nSplit export complete ({len(paths)} files in {output_dir})")
        total_size = sum(os.path.getsize(p) for p in paths.values())
        print(f"Total size: {total_size / 1024 / 1024:.1f} MB")

    else:
        if args.output:
            out_path = args.output
        else:
            ckpt_dir = Path(args.checkpoint).parent
            suffix = "_ctc" if (use_ctc or joint_ctc) else "_ar"
            out_path = str(ckpt_dir / f"model{suffix}.onnx")

        export_single(model, out_path, opset=args.opset)

        if args.quantize:
            quantize_onnx(out_path)

        print(f"\nExport complete: {out_path}")


if __name__ == "__main__":
    main()
