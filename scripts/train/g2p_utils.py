import csv
import math
import os
import random
import re
from dataclasses import dataclass
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from torch import distributed as dist
from torch.utils.data import Dataset

SPECIAL_TOKENS = ("<pad>", "<unk>", "<s>", "</s>")
CTC_BLANK_TOKEN = "<blank>"


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance and hard examples.

    Focal loss down-weights easy examples and focuses on hard ones.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma: Focusing parameter. Higher values focus more on hard examples.
               gamma=0 is equivalent to cross-entropy. Default: 2.0
        alpha: Class weighting factor. Can be a scalar or per-class weights.
               Default: None (no class weighting)
        label_smoothing: Label smoothing factor. Default: 0.0
        ignore_index: Index to ignore in loss computation. Default: -100
        reduction: Reduction method ('mean', 'sum', 'none'). Default: 'mean'
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[Union[float, torch.Tensor]] = None,
        label_smoothing: float = 0.0,
        ignore_index: int = -100,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index
        self.reduction = reduction
        if isinstance(alpha, torch.Tensor):
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = alpha

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            inputs: Logits of shape (N, C) or (N, C, ...) where C is num_classes
            targets: Target labels of shape (N,) or (N, ...)

        Returns:
            Focal loss value
        """
        # Flatten if needed
        if inputs.dim() > 2:
            # (N, C, d1, d2, ...) -> (N * d1 * d2 * ..., C)
            inputs = inputs.transpose(1, -1).contiguous().view(-1, inputs.size(1))
            targets = targets.contiguous().view(-1)

        # Get valid mask
        valid_mask = targets != self.ignore_index
        if not valid_mask.any():
            return inputs.new_zeros(())

        # Filter to valid samples
        inputs = inputs[valid_mask]
        targets = targets[valid_mask]

        num_classes = inputs.size(-1)

        # Apply label smoothing
        if self.label_smoothing > 0:
            with torch.no_grad():
                smooth_targets = torch.zeros_like(inputs)
                smooth_targets.fill_(self.label_smoothing / (num_classes - 1))
                smooth_targets.scatter_(
                    1, targets.unsqueeze(1), 1.0 - self.label_smoothing
                )
        else:
            smooth_targets = F.one_hot(targets, num_classes).float()

        # Compute probabilities
        log_probs = F.log_softmax(inputs, dim=-1)
        probs = log_probs.exp()

        # Compute focal weight: (1 - p_t)^gamma
        p_t = (probs * smooth_targets).sum(dim=-1)
        focal_weight = (1 - p_t) ** self.gamma

        # Compute cross-entropy
        ce_loss = -(smooth_targets * log_probs).sum(dim=-1)

        # Apply focal weight
        focal_loss = focal_weight * ce_loss

        # Apply alpha weighting if provided
        if self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                # Per-class alpha: index by target class
                alpha_t = self.alpha.to(inputs.device)[targets]
                focal_loss = alpha_t * focal_loss
            else:
                focal_loss = self.alpha * focal_loss

        # Apply reduction
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


def contains_kanji(text: str) -> bool:
    """Check if text contains kanji characters."""
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def is_kana_only(text: str) -> bool:
    """Check if text contains only hiragana/katakana."""
    return bool(re.match(r"^[\u3040-\u309f\u30a0-\u30ffー・]+$", text))


class Vocab:
    def __init__(self, tokens: List[str], path: str = "") -> None:
        self.tokens = tokens
        self.token_to_id = {t: i for i, t in enumerate(tokens)}
        self.id_to_token = {i: t for i, t in enumerate(tokens)}
        self.path = path
        missing = [t for t in SPECIAL_TOKENS if t not in self.token_to_id]
        if missing:
            raise ValueError(f"Missing special tokens in vocab: {missing}")
        self.pad_id = self.token_to_id["<pad>"]
        self.unk_id = self.token_to_id["<unk>"]
        self.bos_id = self.token_to_id["<s>"]
        self.eos_id = self.token_to_id["</s>"]
        self.blank_id: Optional[int] = self.token_to_id.get(CTC_BLANK_TOKEN)

    @classmethod
    def from_file(cls, path: str) -> "Vocab":
        with open(path, "r", encoding="utf-8") as f:
            tokens = [line.strip() for line in f if line.strip()]
        return cls(tokens, path=path)

    def encode(self, tokens: Sequence[str], add_bos_eos: bool = False) -> List[int]:
        ids = [self.token_to_id.get(t, self.unk_id) for t in tokens]
        if add_bos_eos:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: Iterable[int], strip_special: bool = True) -> List[str]:
        tokens = [self.id_to_token.get(i, "<unk>") for i in ids]
        if not strip_special:
            return tokens
        return [t for t in tokens if t not in SPECIAL_TOKENS]


@dataclass
class Sample:
    grapheme: str
    src_tokens: List[str]
    phone_tokens: List[str]
    prosody_tokens: List[str]
    is_oov: str


class G2PDataset(Dataset):
    """
    G2P Dataset with support for curriculum learning.

    Args:
        path: Path to TSV file
        lang: Language code ('ja' or 'en')
        max_samples: Maximum samples to load (0 = no limit)
        curriculum_stage: Curriculum learning stage for Japanese:
            - None: Use all data (default)
            - "kana_only": Only hiragana/katakana words (easiest)
            - "simple_kanji": Kana + simple kanji words (OOV=0, short)
            - "all": All data (hardest)
        sample_filter: Optional custom filter function
    """

    def __init__(
        self,
        path: str,
        lang: str,
        max_samples: int = 0,
        curriculum_stage: Optional[str] = None,
        sample_filter: Optional[Callable[[str, str], bool]] = None,
    ) -> None:
        self.samples: List[Sample] = []
        self.lang = lang
        self.curriculum_stage = curriculum_stage

        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                grapheme = row["grapheme"]

                # Apply curriculum filtering for Japanese
                if lang == "ja" and curriculum_stage:
                    if not self._passes_curriculum_filter(grapheme, curriculum_stage):
                        continue

                # Apply custom filter if provided
                if sample_filter and not sample_filter(grapheme, row.get("is_oov", "0")):
                    continue

                src_tokens = tokenize_grapheme(lang, grapheme)
                phone_tokens = parse_target(row["phones"])
                prosody_tokens = parse_target(row["prosody_or_stress"])
                self.samples.append(
                    Sample(
                        grapheme=grapheme,
                        src_tokens=src_tokens,
                        phone_tokens=phone_tokens,
                        prosody_tokens=prosody_tokens,
                        is_oov=row.get("is_oov", "0"),
                    )
                )
                if max_samples and len(self.samples) >= max_samples:
                    break

    def _passes_curriculum_filter(self, grapheme: str, stage: str) -> bool:
        """Check if sample passes curriculum stage filter."""
        if stage == "kana_only":
            # Only hiragana/katakana (no kanji)
            return is_kana_only(grapheme)
        elif stage == "simple_kanji":
            # Kana or simple kanji (short words, typically single reading)
            if is_kana_only(grapheme):
                return True
            # Include short kanji words (1-2 chars) which are more predictable
            if contains_kanji(grapheme) and len(grapheme) <= 2:
                return True
            return False
        elif stage == "all":
            return True
        else:
            # Unknown stage, include everything
            return True

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        return self.samples[idx]


class MixedG2PDataset(Dataset):
    """Mixed word-level + sentence-level dataset for domain adaptation.

    Samples from both datasets with a configurable word_ratio to reduce
    domain mismatch between word-level evaluation and sentence-level training.

    Args:
        word_path: Path to word-level TSV
        sentence_path: Path to sentence-level TSV
        lang: Language code
        word_ratio: Fraction of samples drawn from word dataset (0.0-1.0)
        max_samples: Maximum total samples (0 = no limit)
    """

    def __init__(
        self,
        word_path: str,
        sentence_path: str,
        lang: str,
        word_ratio: float = 0.3,
        max_samples: int = 0,
    ) -> None:
        self.word_ds = G2PDataset(word_path, lang=lang)
        self.sentence_ds = G2PDataset(sentence_path, lang=lang)
        self.word_ratio = word_ratio

        # Build interleaved index
        n_word = len(self.word_ds)
        n_sentence = len(self.sentence_ds)
        total = n_word + n_sentence
        if max_samples and max_samples < total:
            total = max_samples

        self._indices: List[Tuple[str, int]] = []
        w_count = int(total * word_ratio)
        s_count = total - w_count

        # Sample indices (with wrap-around if needed)
        for i in range(min(w_count, n_word)):
            self._indices.append(("word", i))
        for i in range(min(s_count, n_sentence)):
            self._indices.append(("sentence", i))

        # Shuffle the combined indices
        random.shuffle(self._indices)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> Sample:
        source, i = self._indices[idx]
        if source == "word":
            return self.word_ds[i]
        return self.sentence_ds[i]


class CurriculumScheduler:
    """
    Curriculum learning scheduler for G2P training.

    Schedules curriculum stages based on epoch number:
    - Stage 1 (epochs 1 to stage1_epochs): kana_only
    - Stage 2 (epochs stage1_epochs+1 to stage2_epochs): simple_kanji
    - Stage 3 (epochs > stage2_epochs): all

    Args:
        stage1_epochs: Number of epochs for kana-only stage
        stage2_epochs: Number of epochs for simple kanji stage (cumulative)
    """

    def __init__(
        self,
        stage1_epochs: int = 30,
        stage2_epochs: int = 60,
    ):
        self.stage1_epochs = stage1_epochs
        self.stage2_epochs = stage2_epochs

    def get_stage(self, epoch: int) -> str:
        """Get curriculum stage for given epoch (1-indexed)."""
        if epoch <= self.stage1_epochs:
            return "kana_only"
        elif epoch <= self.stage2_epochs:
            return "simple_kanji"
        else:
            return "all"

    def get_stage_name(self, stage: str) -> str:
        """Get human-readable stage name."""
        names = {
            "kana_only": "Stage 1: Kana only",
            "simple_kanji": "Stage 2: + Simple kanji",
            "all": "Stage 3: All data",
        }
        return names.get(stage, stage)


def tokenize_grapheme(lang: str, text: str) -> List[str]:
    if lang == "en":
        text = text.upper()
    return list(text)


def parse_target(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    return text.split()


def make_collate_fn(
    src_vocab: Vocab, phone_vocab: Vocab, prosody_vocab: Vocab
):
    def collate(batch: List[Sample]) -> Dict[str, torch.Tensor | List[str]]:
        src_ids = [src_vocab.encode(s.src_tokens, add_bos_eos=False) for s in batch]
        phone_ids = [phone_vocab.encode(s.phone_tokens, add_bos_eos=True) for s in batch]
        prosody_ids = [
            prosody_vocab.encode(s.prosody_tokens, add_bos_eos=True) for s in batch
        ]

        src_max = max(len(x) for x in src_ids) if src_ids else 0
        phone_max = max(len(x) for x in phone_ids) if phone_ids else 0
        prosody_max = max(len(x) for x in prosody_ids) if prosody_ids else 0

        def pad(seqs: List[List[int]], max_len: int, pad_id: int) -> torch.Tensor:
            out = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
            for i, seq in enumerate(seqs):
                out[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            return out

        batch_src = pad(src_ids, src_max, src_vocab.pad_id)
        batch_phone = pad(phone_ids, phone_max, phone_vocab.pad_id)
        batch_prosody = pad(prosody_ids, prosody_max, prosody_vocab.pad_id)

        return {
            "src": batch_src,
            "phones": batch_phone,
            "prosody": batch_prosody,
            "grapheme": [s.grapheme for s in batch],
            "is_oov": [s.is_oov for s in batch],
        }

    return collate


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class ConformerConvModule(nn.Module):
    """Conformer-style depthwise separable convolution module."""

    def __init__(self, d_model: int, conv_kernel: int = 31, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, conv_kernel,
                      padding=conv_kernel // 2, groups=d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, 1),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        residual = x
        x = self.layer_norm(x)
        x = x.transpose(1, 2)  # (batch, d_model, seq_len)
        x = self.conv(x)
        x = x.transpose(1, 2)  # (batch, seq_len, d_model)
        return residual + x


class G2PModel(nn.Module):
    """G2P Transformer model with support for Pre-LN, shared decoder, Conformer, and joint CTC."""

    def __init__(
        self,
        src_vocab: Vocab,
        phone_vocab: Vocab,
        prosody_vocab: Vocab,
        d_model: int = 256,
        nhead: int = 4,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        use_rope: bool = False,  # Ignored, kept for config compatibility
        use_ctc: bool = False,
        norm_first: bool = False,
        shared_decoder: bool = False,
        conformer: bool = False,
        conformer_kernel: int = 31,
        joint_ctc: bool = False,
    ) -> None:
        super().__init__()
        self.src_vocab = src_vocab
        self.phone_vocab = phone_vocab
        self.prosody_vocab = prosody_vocab
        self.use_ctc = use_ctc
        self.shared_decoder = shared_decoder
        self.joint_ctc = joint_ctc
        self.d_model = d_model

        # Encoder
        self.src_embed = nn.Embedding(len(src_vocab.tokens), d_model, padding_idx=src_vocab.pad_id)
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

        # Optional Conformer convolution modules (one per encoder layer)
        self.conformer_modules = None
        if conformer:
            self.conformer_modules = nn.ModuleList([
                ConformerConvModule(d_model, conv_kernel=conformer_kernel, dropout=dropout)
                for _ in range(num_encoder_layers)
            ])

        # CTC-only mode (no decoder)
        if use_ctc and not joint_ctc:
            self.phone_ctc_head = nn.Linear(d_model, len(phone_vocab.tokens))
            self.prosody_ctc_head = nn.Linear(d_model, len(prosody_vocab.tokens))
        else:
            # Joint CTC + Attention: add CTC heads alongside decoder
            if joint_ctc:
                self.phone_ctc_head = nn.Linear(d_model, len(phone_vocab.tokens))
                self.prosody_ctc_head = nn.Linear(d_model, len(prosody_vocab.tokens))

            # Shared decoder: single decoder with stream-specific heads
            if shared_decoder:
                dec_layer = nn.TransformerDecoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    batch_first=True,
                    norm_first=norm_first,
                )
                self.shared_dec = nn.TransformerDecoder(
                    dec_layer, num_layers=num_decoder_layers
                )
                if norm_first:
                    self.decoder_final_norm = nn.LayerNorm(d_model)
                else:
                    self.decoder_final_norm = None

                # Stream-specific components
                self.phone_embed = nn.Embedding(
                    len(phone_vocab.tokens), d_model, padding_idx=phone_vocab.pad_id
                )
                self.phone_pos = PositionalEncoding(d_model, dropout=dropout)
                self.phone_head_norm = nn.LayerNorm(d_model)
                self.phone_out = nn.Linear(d_model, len(phone_vocab.tokens))

                self.prosody_embed = nn.Embedding(
                    len(prosody_vocab.tokens), d_model, padding_idx=prosody_vocab.pad_id
                )
                self.prosody_pos = PositionalEncoding(d_model, dropout=dropout)
                self.prosody_head_norm = nn.LayerNorm(d_model)
                self.prosody_out = nn.Linear(d_model, len(prosody_vocab.tokens))
            else:
                # Dual decoder (original architecture)
                dec_layer_phone = nn.TransformerDecoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    batch_first=True,
                    norm_first=norm_first,
                )
                self.phone_embed = nn.Embedding(
                    len(phone_vocab.tokens), d_model, padding_idx=phone_vocab.pad_id
                )
                self.phone_pos = PositionalEncoding(d_model, dropout=dropout)
                self.phone_decoder = nn.TransformerDecoder(dec_layer_phone, num_layers=num_decoder_layers)
                self.phone_out = nn.Linear(d_model, len(phone_vocab.tokens))

                dec_layer_prosody = nn.TransformerDecoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    batch_first=True,
                    norm_first=norm_first,
                )
                self.prosody_embed = nn.Embedding(
                    len(prosody_vocab.tokens), d_model, padding_idx=prosody_vocab.pad_id
                )
                self.prosody_pos = PositionalEncoding(d_model, dropout=dropout)
                self.prosody_decoder = nn.TransformerDecoder(
                    dec_layer_prosody, num_layers=num_decoder_layers
                )
                self.prosody_out = nn.Linear(d_model, len(prosody_vocab.tokens))

    def encode(self, src: torch.Tensor, src_key_padding_mask: torch.Tensor) -> torch.Tensor:
        src_emb = self.src_pos(self.src_embed(src))

        if self.conformer_modules is not None:
            # Interleave transformer layers with conformer conv modules
            x = src_emb
            for layer, conv in zip(self.encoder.layers, self.conformer_modules):
                x = layer(x, src_key_padding_mask=src_key_padding_mask)
                x = conv(x)
        else:
            x = self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

        if self.encoder_final_norm is not None:
            x = self.encoder_final_norm(x)
        return x

    def decode_phones(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_ctc and not self.joint_ctc:
            raise RuntimeError("decode_phones not available in CTC-only mode")
        tgt_mask = generate_square_subsequent_mask(tgt.size(1), tgt.device)
        tgt_emb = self.phone_pos(self.phone_embed(tgt))

        if self.shared_decoder:
            out = self.shared_dec(
                tgt_emb, memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=(tgt == self.phone_vocab.pad_id),
                memory_key_padding_mask=src_key_padding_mask,
            )
            if self.decoder_final_norm is not None:
                out = self.decoder_final_norm(out)
            out = self.phone_head_norm(out)
        else:
            out = self.phone_decoder(
                tgt_emb, memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=(tgt == self.phone_vocab.pad_id),
                memory_key_padding_mask=src_key_padding_mask,
            )
        return self.phone_out(out)

    def decode_prosody(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_ctc and not self.joint_ctc:
            raise RuntimeError("decode_prosody not available in CTC-only mode")
        tgt_mask = generate_square_subsequent_mask(tgt.size(1), tgt.device)
        tgt_emb = self.prosody_pos(self.prosody_embed(tgt))

        if self.shared_decoder:
            out = self.shared_dec(
                tgt_emb, memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=(tgt == self.prosody_vocab.pad_id),
                memory_key_padding_mask=src_key_padding_mask,
            )
            if self.decoder_final_norm is not None:
                out = self.decoder_final_norm(out)
            out = self.prosody_head_norm(out)
        else:
            out = self.prosody_decoder(
                tgt_emb, memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=(tgt == self.prosody_vocab.pad_id),
                memory_key_padding_mask=src_key_padding_mask,
            )
        return self.prosody_out(out)

    def forward(
        self,
        src: torch.Tensor,
        phones_in: Optional[torch.Tensor] = None,
        prosody_in: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        src_key_padding_mask = src == self.src_vocab.pad_id
        memory = self.encode(src, src_key_padding_mask)

        if self.use_ctc and not self.joint_ctc:
            phone_logits = self.phone_ctc_head(memory)
            prosody_logits = self.prosody_ctc_head(memory)
            return phone_logits, prosody_logits

        if self.joint_ctc:
            phone_ctc_logits = self.phone_ctc_head(memory)
            prosody_ctc_logits = self.prosody_ctc_head(memory)
            if phones_in is None:
                # CTC-only inference
                return phone_ctc_logits, prosody_ctc_logits
            phone_logits = self.decode_phones(phones_in, memory, src_key_padding_mask)
            prosody_logits = self.decode_prosody(prosody_in, memory, src_key_padding_mask)
            return phone_logits, prosody_logits, phone_ctc_logits, prosody_ctc_logits

        phone_logits = self.decode_phones(phones_in, memory, src_key_padding_mask)
        prosody_logits = self.decode_prosody(prosody_in, memory, src_key_padding_mask)
        return phone_logits, prosody_logits


def generate_square_subsequent_mask(size: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(size, size, device=device), diagonal=1).bool()


def ctc_greedy_decode(logits: torch.Tensor, blank_id: int) -> List[List[int]]:
    """Greedy CTC decoding: collapse repeats and remove blanks."""
    pred_ids = logits.argmax(dim=-1)
    results = []
    for seq in pred_ids:
        decoded = []
        prev = -1
        for tok in seq.tolist():
            if tok != blank_id and tok != prev:
                decoded.append(tok)
            prev = tok
        results.append(decoded)
    return results


def greedy_decode(
    model: G2PModel,
    src: torch.Tensor,
    src_key_padding_mask: torch.Tensor,
    bos_id: int,
    eos_id: int,
    max_len: int,
    stream: str,
) -> torch.Tensor:
    memory = model.encode(src, src_key_padding_mask)
    return greedy_decode_with_memory(
        model, memory, src_key_padding_mask, bos_id, eos_id, max_len, stream,
    )


def greedy_decode_with_memory(
    model: G2PModel,
    memory: torch.Tensor,
    src_key_padding_mask: torch.Tensor,
    bos_id: int,
    eos_id: int,
    max_len: int,
    stream: str,
    max_len_ratio: float = 0.0,
    repetition_penalty: float = 1.0,
) -> torch.Tensor:
    """Greedy decode using pre-computed encoder memory.

    Args:
        max_len_ratio: If > 0, effective max_len = min(max_len, src_len * ratio + 5)
        repetition_penalty: If > 1.0, penalize already-generated tokens in logits
    """
    batch_size = memory.size(0)
    device = memory.device

    # Apply length ratio constraint
    effective_max_len = max_len
    if max_len_ratio > 0:
        src_len = (~src_key_padding_mask).sum(dim=1).max().item()
        effective_max_len = min(max_len, int(src_len * max_len_ratio + 5))

    ys = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    for _ in range(effective_max_len):
        if stream == "phones":
            logits = model.decode_phones(ys, memory, src_key_padding_mask)
        elif stream == "prosody":
            logits = model.decode_prosody(ys, memory, src_key_padding_mask)
        else:
            raise ValueError(f"Unknown stream: {stream}")
        next_logits = logits[:, -1, :]  # (batch, vocab)

        # Apply repetition penalty
        if repetition_penalty > 1.0:
            for b in range(batch_size):
                if not finished[b]:
                    prev_tokens = ys[b].unique()
                    next_logits[b, prev_tokens] /= repetition_penalty

        next_token = next_logits.argmax(-1)
        next_token = torch.where(finished, torch.full_like(next_token, eos_id), next_token)
        ys = torch.cat([ys, next_token[:, None]], dim=1)
        finished |= next_token == eos_id
        if finished.all():
            break
    return ys


def beam_search_decode_with_memory(
    model: G2PModel,
    memory: torch.Tensor,
    src_key_padding_mask: torch.Tensor,
    bos_id: int,
    eos_id: int,
    max_len: int,
    stream: str,
    beam_size: int = 5,
    length_penalty: float = 1.0,
    max_len_ratio: float = 3.0,
) -> torch.Tensor:
    """Beam search decode using pre-computed encoder memory.

    Returns tensor of shape (batch, seq_len) with best hypothesis for each sample.
    """
    batch_size = memory.size(0)
    device = memory.device

    # Apply length ratio constraint
    effective_max_len = max_len
    if max_len_ratio > 0:
        src_len = (~src_key_padding_mask).sum(dim=1).max().item()
        effective_max_len = min(max_len, int(src_len * max_len_ratio + 5))

    all_best: List[List[int]] = []

    for b in range(batch_size):
        # Extract single-sample memory: (1, src_len, d_model)
        mem_b = memory[b:b+1]
        mask_b = src_key_padding_mask[b:b+1]

        # Each hypothesis: (log_prob, token_list)
        hypotheses = [(0.0, [bos_id])]
        completed = []

        for step in range(effective_max_len):
            candidates = []
            for score, tokens in hypotheses:
                if tokens[-1] == eos_id:
                    completed.append((score, tokens))
                    continue

                tgt = torch.tensor([tokens], dtype=torch.long, device=device)
                if stream == "phones":
                    logits = model.decode_phones(tgt, mem_b, mask_b)
                else:
                    logits = model.decode_prosody(tgt, mem_b, mask_b)

                log_probs = torch.log_softmax(logits[0, -1, :], dim=-1)
                topk_log_probs, topk_ids = log_probs.topk(beam_size)

                for k in range(beam_size):
                    new_score = score + topk_log_probs[k].item()
                    new_tokens = tokens + [topk_ids[k].item()]
                    candidates.append((new_score, new_tokens))

            if not candidates:
                break

            # Score with length penalty
            def _score(item):
                s, toks = item
                length = len(toks) - 1  # Exclude BOS
                return s / (length ** length_penalty) if length > 0 else s

            candidates.sort(key=_score, reverse=True)
            hypotheses = candidates[:beam_size]

            # Early termination if all beams ended
            if all(h[-1] == eos_id for _, h in hypotheses):
                completed.extend(hypotheses)
                break

        # Add remaining hypotheses
        completed.extend(hypotheses)

        # Select best
        if completed:
            best = max(completed, key=lambda x: x[0] / max(len(x[1]) - 1, 1) ** length_penalty)
            all_best.append(best[1])
        else:
            all_best.append([bos_id, eos_id])

    # Pad to same length
    max_out_len = max(len(seq) for seq in all_best)
    result = torch.full((batch_size, max_out_len), eos_id, dtype=torch.long, device=device)
    for i, seq in enumerate(all_best):
        result[i, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    return result


def resolve_device(device_str: str | None = None) -> torch.device:
    if device_str and device_str != "auto":
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def init_distributed(device: torch.device) -> Tuple[bool, int, int, int]:
    if not is_distributed():
        return False, 0, 1, 0
    backend = "nccl" if device.type == "cuda" else "gloo"
    dist.init_process_group(backend=backend, init_method="env://")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return True, rank, world_size, local_rank


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


def reduce_sum(value: float, device: torch.device) -> float:
    if not (dist.is_available() and dist.is_initialized()):
        return value
    tensor = torch.tensor(value, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item())


def load_env(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            os.environ.setdefault(key, val)


def levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def levenshtein_with_backtrace(
    a: Sequence[str], b: Sequence[str]
) -> Tuple[int, List[Tuple[str, Optional[str], Optional[str]]]]:
    """Full DP levenshtein with backtrace for alignment analysis.

    Returns (distance, alignment) where alignment is a list of
    (op, ref_token, hyp_token) tuples.
    op is one of: "match", "sub", "ins", "del".
    """
    m, n = len(a), len(b)
    # Build full DP matrix
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    # Backtrace
    alignment: List[Tuple[str, Optional[str], Optional[str]]] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if a[i - 1] == b[j - 1] else 1):
            if a[i - 1] == b[j - 1]:
                alignment.append(("match", a[i - 1], b[j - 1]))
            else:
                alignment.append(("sub", a[i - 1], b[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            alignment.append(("del", a[i - 1], None))
            i -= 1
        else:
            alignment.append(("ins", None, b[j - 1]))
            j -= 1
    alignment.reverse()
    return dp[m][n], alignment


def compute_per(refs: List[List[str]], hyps: List[List[str]]) -> Tuple[float, int, int]:
    total_dist = 0
    total_len = 0
    for r, h in zip(refs, hyps):
        total_dist += levenshtein(r, h)
        total_len += len(r)
    per = total_dist / total_len if total_len else 0.0
    return per, total_dist, total_len


def compute_wer(refs: List[List[str]], hyps: List[List[str]]) -> Tuple[float, int, int]:
    """Word Error Rate: fraction of words with any phoneme error."""
    errors = sum(1 for r, h in zip(refs, hyps) if r != h)
    total = len(refs)
    wer = errors / total if total else 0.0
    return wer, errors, total


def compute_alignment_stats(
    refs: List[List[str]], hyps: List[List[str]], top_n: int = 20
) -> Dict[str, Any]:
    """Compute edit operation breakdown and top phone confusions in one pass.

    Returns dict with keys:
        insertions, deletions, substitutions, total_ref_len: int
        top_confusions: [(ref_phone, hyp_phone, count), ...]
    """
    insertions = 0
    deletions = 0
    substitutions = 0
    total_ref_len = 0
    confusion_counts: Counter = Counter()

    for r, h in zip(refs, hyps):
        total_ref_len += len(r)
        _, alignment = levenshtein_with_backtrace(r, h)
        for op, ref_tok, hyp_tok in alignment:
            if op == "sub":
                substitutions += 1
                confusion_counts[(ref_tok, hyp_tok)] += 1
            elif op == "ins":
                insertions += 1
                confusion_counts[("<eps>", hyp_tok)] += 1
            elif op == "del":
                deletions += 1
                confusion_counts[(ref_tok, "<del>")] += 1

    top_confusions = [
        (ref_p, hyp_p, cnt)
        for (ref_p, hyp_p), cnt in confusion_counts.most_common(top_n)
    ]

    return {
        "insertions": insertions,
        "deletions": deletions,
        "substitutions": substitutions,
        "total_ref_len": total_ref_len,
        "top_confusions": top_confusions,
    }


def compute_stress_accuracy(
    refs: List[List[str]], hyps: List[List[str]]
) -> Tuple[float, float]:
    total_dist = 0
    total_len = 0
    for r, h in zip(refs, hyps):
        total_dist += levenshtein(r, h)
        total_len += len(r)
    ser = total_dist / total_len if total_len else 0.0
    acc = 1.0 - ser
    return ser, acc


def compute_prosody_f1(
    refs: List[List[str]],
    hyps: List[List[str]],
    symbols: str = "^$?_#[]",
) -> Tuple[float, float, float]:
    sym = set(symbols)
    tp = fp = fn = 0
    for r, h in zip(refs, hyps):
        r_set = {(i, t) for i, t in enumerate(r) if t in sym}
        h_set = {(i, t) for i, t in enumerate(h) if t in sym}
        tp += len(r_set & h_set)
        fp += len(h_set - r_set)
        fn += len(r_set - h_set)
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return f1, precision, recall


def compute_per_symbol_prosody_f1(
    refs: List[List[str]],
    hyps: List[List[str]],
    symbols: str = "^$?_#[]",
) -> Dict[str, Tuple[float, float, float, int]]:
    """Per-symbol prosody F1 using position-based matching.

    Returns {symbol: (f1, precision, recall, support)} where support
    is the number of occurrences in the reference.
    """
    sym_list = list(symbols)
    # Per-symbol TP/FP/FN
    tp: Dict[str, int] = {s: 0 for s in sym_list}
    fp: Dict[str, int] = {s: 0 for s in sym_list}
    fn: Dict[str, int] = {s: 0 for s in sym_list}
    support: Dict[str, int] = {s: 0 for s in sym_list}

    sym_set = set(sym_list)
    for r, h in zip(refs, hyps):
        r_set = {(i, t) for i, t in enumerate(r) if t in sym_set}
        h_set = {(i, t) for i, t in enumerate(h) if t in sym_set}
        matched = r_set & h_set
        for _, t in matched:
            tp[t] += 1
        for _, t in (h_set - r_set):
            fp[t] += 1
        for _, t in (r_set - h_set):
            fn[t] += 1
        for _, t in r_set:
            support[t] += 1

    result: Dict[str, Tuple[float, float, float, int]] = {}
    for s in sym_list:
        p = tp[s] / (tp[s] + fp[s]) if (tp[s] + fp[s]) else 1.0
        r = tp[s] / (tp[s] + fn[s]) if (tp[s] + fn[s]) else 1.0
        f = (2 * p * r / (p + r)) if (p + r) else 0.0
        result[s] = (f, p, r, support[s])
    return result


def compute_length_stratified_per(
    refs: List[List[str]],
    hyps: List[List[str]],
    buckets: Optional[List[Tuple[int, int]]] = None,
) -> List[Tuple[str, float, int, int, int]]:
    """PER stratified by reference phoneme length.

    Returns [(bucket_label, per, edit_dist, ref_len, num_samples), ...].
    """
    if buckets is None:
        buckets = [(1, 3), (4, 6), (7, 10), (11, 999)]

    # Group by bucket
    bucket_data: Dict[str, List[Tuple[List[str], List[str]]]] = {}
    for lo, hi in buckets:
        label = f"{lo}-{hi}" if hi < 999 else f"{lo}+"
        bucket_data[label] = []

    for r, h in zip(refs, hyps):
        rlen = len(r)
        for lo, hi in buckets:
            if lo <= rlen <= hi:
                label = f"{lo}-{hi}" if hi < 999 else f"{lo}+"
                bucket_data[label].append((r, h))
                break

    results: List[Tuple[str, float, int, int, int]] = []
    for lo, hi in buckets:
        label = f"{lo}-{hi}" if hi < 999 else f"{lo}+"
        pairs = bucket_data[label]
        if not pairs:
            results.append((label, 0.0, 0, 0, 0))
            continue
        bucket_refs = [p[0] for p in pairs]
        bucket_hyps = [p[1] for p in pairs]
        per, dist, ref_len = compute_per(bucket_refs, bucket_hyps)
        results.append((label, per, dist, ref_len, len(pairs)))
    return results
