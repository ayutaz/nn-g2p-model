# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## プロジェクト概要

日本語・英語対応のニューラル Grapheme-to-Phoneme (G2P) モデル。Transformer encoder-decoder で音素とプロソディ/ストレスを同時に予測する dual-stream アーキテクチャ。

## よく使うコマンド

```bash
# 依存関係インストール
uv sync

# ユニットテスト
python -m pytest tests/test_g2p_utils.py -v

# スモークテスト（エンドツーエンド）
python -m pytest tests/test_train_eval_smoke.py -v

# 全テスト
python -m pytest tests/ -v

# 学習（英語）
python scripts/train/train_g2p.py --config configs/train/en_small.yaml

# 学習（日本語）
python scripts/train/train_g2p.py --config configs/train/ja_small.yaml

# 評価
python scripts/train/eval_g2p.py --config configs/train/en_small.yaml \
    --checkpoint checkpoints/en_small/model.pt --split dev

# ボキャブラリ再構築
python scripts/train/build_vocab.py --input data/train/en_train.tsv data/eval/en_*.tsv --lang en

# 文レベルデータセット生成（日本語）
python scripts/train/build_sentence_dataset_ja.py \
    --source wikipedia \
    --max-sentences 1000000 \
    --workers 80 \
    --output data/train/ja_sentence_train.tsv \
    --dev-split 0.02 \
    --dev-output data/eval/ja_sentence_dev.tsv

# 文レベル学習（日本語）
python scripts/train/train_g2p.py --config configs/train/ja_sentence_focal.yaml
```

学習時に `--device cpu|cuda|mps`、`--max-samples N`、`--epochs N` でオーバーライド可能。

## アーキテクチャ

### モデル (`scripts/train/g2p_utils.py`)

`G2PModel`: Transformer encoder + dual decoder（音素用・プロソディ/ストレス用）。入力は文字単位トークン化（英語は大文字化、日本語はそのまま）。損失は `w_phone * phone_loss + w_prosody * prosody_loss` の加重和。

### データ形式

TSV 4カラム: `lang`, `grapheme`, `phones`（IPA、スペース区切り）, `prosody_or_stress`, `is_oov`。英語ストレスは 0/1/2、日本語プロソディは `^ $ ? _ # [ ]` 記号。

### 評価指標

- **PER** (Phoneme Error Rate): 編集距離ベース
- **英語**: ストレス正解率 (1 - SER)
- **日本語**: プロソディ F1

### ボキャブラリファイル (`configs/vocab/`)

特殊トークン `<pad>`, `<unk>`, `<s>`, `</s>` が先頭。`build_vocab.py` で再生成。

## 環境変数

- `WANDB_API_KEY`: wandb 有効時に必須（未設定で即座にエラー）
- DDP用: `WORLD_SIZE`, `RANK`, `MASTER_ADDR`, `MASTER_PORT`, `LOCAL_RANK`
- `.env` ファイルは `load_env()` で自動読み込み

## 言語

ドキュメント (`docs/`) はすべて日本語。コミットメッセージとコード内コメントは英語。
