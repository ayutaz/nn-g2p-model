import csv
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
from torch import nn
from torch import distributed as dist
from torch.utils.data import Dataset

SPECIAL_TOKENS = ("<pad>", "<unk>", "<s>", "</s>")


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
    def __init__(
        self,
        path: str,
        lang: str,
        max_samples: int = 0,
    ) -> None:
        self.samples: List[Sample] = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                grapheme = row["grapheme"]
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

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        return self.samples[idx]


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


class G2PModel(nn.Module):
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
    ) -> None:
        super().__init__()
        self.src_vocab = src_vocab
        self.phone_vocab = phone_vocab
        self.prosody_vocab = prosody_vocab

        self.src_embed = nn.Embedding(len(src_vocab.tokens), d_model, padding_idx=src_vocab.pad_id)
        self.src_pos = PositionalEncoding(d_model, dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_encoder_layers, enable_nested_tensor=False
        )

        dec_layer_phone = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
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
        return self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

    def decode_phones(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        tgt_mask = generate_square_subsequent_mask(tgt.size(1), tgt.device)
        tgt_emb = self.phone_pos(self.phone_embed(tgt))
        out = self.phone_decoder(
            tgt_emb,
            memory,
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
        tgt_mask = generate_square_subsequent_mask(tgt.size(1), tgt.device)
        tgt_emb = self.prosody_pos(self.prosody_embed(tgt))
        out = self.prosody_decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=(tgt == self.prosody_vocab.pad_id),
            memory_key_padding_mask=src_key_padding_mask,
        )
        return self.prosody_out(out)

    def forward(
        self,
        src: torch.Tensor,
        phones_in: torch.Tensor,
        prosody_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src_key_padding_mask = src == self.src_vocab.pad_id
        memory = self.encode(src, src_key_padding_mask)
        phone_logits = self.decode_phones(phones_in, memory, src_key_padding_mask)
        prosody_logits = self.decode_prosody(prosody_in, memory, src_key_padding_mask)
        return phone_logits, prosody_logits


def generate_square_subsequent_mask(size: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(size, size, device=device), diagonal=1).bool()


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


def compute_per(refs: List[List[str]], hyps: List[List[str]]) -> Tuple[float, int, int]:
    total_dist = 0
    total_len = 0
    for r, h in zip(refs, hyps):
        total_dist += levenshtein(r, h)
        total_len += len(r)
    per = total_dist / total_len if total_len else 0.0
    return per, total_dist, total_len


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
    batch_size = src.size(0)
    ys = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=src.device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=src.device)
    for _ in range(max_len):
        if stream == "phones":
            logits = model.decode_phones(ys, memory, src_key_padding_mask)
        elif stream == "prosody":
            logits = model.decode_prosody(ys, memory, src_key_padding_mask)
        else:
            raise ValueError(f"Unknown stream: {stream}")
        next_token = logits[:, -1, :].argmax(-1)
        ys = torch.cat([ys, next_token[:, None]], dim=1)
        finished |= next_token == eos_id
        if finished.all():
            break
    return ys
