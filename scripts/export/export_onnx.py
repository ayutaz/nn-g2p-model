#!/usr/bin/env python3
"""Export a trained G2P model to ONNX format with optional INT8 quantization."""
import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "train")
sys.path.append(TRAIN_DIR)

from g2p_utils import G2PModel, Vocab  # noqa: E402


def _load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class EncoderWrapper(torch.nn.Module):
    """Wraps the encoder for ONNX export."""

    def __init__(self, model: G2PModel):
        super().__init__()
        self.model = model

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        src_key_padding_mask = src == self.model.src_vocab.pad_id
        return self.model.encode(src, src_key_padding_mask)


class CTCWrapper(torch.nn.Module):
    """Wraps CTC model (encoder + dual heads) for ONNX export."""

    def __init__(self, model: G2PModel):
        super().__init__()
        self.model = model

    def forward(self, src: torch.Tensor):
        phone_logits, prosody_logits = self.model(src)
        return phone_logits, prosody_logits


def main() -> None:
    ap = argparse.ArgumentParser(description="Export G2P model to ONNX")
    ap.add_argument("--config", required=True, help="YAML config path")
    ap.add_argument("--checkpoint", required=True, help="Checkpoint path")
    ap.add_argument("--output", default="", help="Output ONNX path")
    ap.add_argument("--quantize", action="store_true", help="Apply INT8 dynamic quantization")
    ap.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    args = ap.parse_args()

    config = _load_config(args.config)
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

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Determine output path
    if args.output:
        out_path = args.output
    else:
        ckpt_dir = Path(args.checkpoint).parent
        suffix = "_ctc" if use_ctc else "_ar"
        out_path = str(ckpt_dir / f"model{suffix}.onnx")

    dummy_src = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    # Use legacy ONNX exporter (dynamo=False) to avoid onnxscript dependency
    export_kwargs = dict(opset_version=args.opset, dynamo=False)

    if use_ctc:
        wrapper = CTCWrapper(model)
        torch.onnx.export(
            wrapper,
            (dummy_src,),
            out_path,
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
        # For AR models, export encoder only (decoder requires iterative calls)
        wrapper = EncoderWrapper(model)
        torch.onnx.export(
            wrapper,
            (dummy_src,),
            out_path,
            input_names=["src"],
            output_names=["memory"],
            dynamic_axes={
                "src": {0: "batch", 1: "src_len"},
                "memory": {0: "batch", 1: "src_len"},
            },
            **export_kwargs,
        )

    print(f"Exported ONNX model to {out_path}")
    onnx_size = os.path.getsize(out_path)
    print(f"ONNX model size: {onnx_size / 1024 / 1024:.1f} MB")

    if args.quantize:
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType

            quant_path = out_path.replace(".onnx", "_int8.onnx")
            quantize_dynamic(
                out_path,
                quant_path,
                weight_type=QuantType.QInt8,
            )
            quant_size = os.path.getsize(quant_path)
            print(f"Quantized (INT8) model: {quant_path}")
            print(f"Quantized model size: {quant_size / 1024 / 1024:.1f} MB")
        except ImportError:
            print("onnxruntime not installed. Skipping quantization.")
            print("Install with: pip install onnxruntime")


if __name__ == "__main__":
    main()
