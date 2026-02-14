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

## 現状サマリ（2026-02-14）

### ベストモデル: M7（Conformer + クラス別Focal Loss）

| ベンチマーク | PER | Prosody F1 | 備考 |
|-------------|-----|------------|------|
| WikiPron (IPA正規化あり) | **3.45%** | N/A | 26,251サンプル、目標 < 8.9% **達成** |
| ja_test | **0.28%** | **0.807** | 1,000サンプル、目標 > 0.80 **達成** |

- M4ベースにConformer有効化 + クラス別Focal Loss + Prosody重み増加で Prosody F1 0.784→0.807 に改善
- WikiPron PER は M4 とほぼ同等（3.43%→3.45%）、CharsiuG2P (7.36%) を大幅上回る
- **PER・Prosody 両目標を達成**

### 公開モデルとの比較（WikiPron 26,251語, beam=1）

| モデル | パラメータ数 | PER | WER | 推論速度 |
|--------|------------|-----|-----|---------|
| **M7** | **22M** | **3.45%** | **19.26%** | **537 w/s** |
| CharsiuG2P | 300M | 7.36% | 34.95% | 127 w/s |
| fdemelo-8l | 7.28M | 179.19% | 100.00% | 363 w/s |
| fdemelo-12l | 12M | 450.75% | 100.00% | 63 w/s |

M7 は CharsiuG2P に対し 14分の1 のパラメータ数で PER 2.1倍良好、推論速度 4.2倍高速。fdemelo モデルはローマ字日本語のみで学習されておりかな入力は学習分布外（OOD）のため実用不可。

### 重要ファイルパス

| 用途 | パス |
|------|------|
| M7 チェックポイント | `checkpoints/ja_m7/best_model.pt` |
| M7 config | `configs/train/ja_m7.yaml` |
| M4 チェックポイント | `checkpoints/ja_improved_v2_pseudo/best_model.pt` |
| M4 評価用 config | `configs/train/ja_m6a.yaml`（M4 vocab を参照） |
| WikiPron 生データ | `data/eval/ja_wikipron.tsv` |
| WikiPron 変換済み | `data/eval/ja_wikipron_converted.tsv` |
| IPA正規化 | `scripts/data/normalize_ipa.py` |
| WikiPron変換 | `scripts/data/convert_wikipron.py` |
| マイルストーン結果 | `docs/eval/milestone_results.md` |
| CharsiuG2P比較 | `scripts/eval/benchmark_charsiug2p.py` |
| 改善提案 | `docs/improvement/post_m4_improvement_proposals.md` |

### 残りの課題

1. **e→i 長母音混同**（1,915件）: `e e` → `e i` の二重母音混同
2. **o→u 長母音混同**（1,097件）: `o o` → `o u` の二重母音混同
3. 長母音トークン `e:` / `o:` 導入の検討（vocab変更が必要）

### 評価コマンド

```bash
# WikiPron 評価（M7 best model）
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train/eval_g2p.py \
    --config configs/train/ja_m7.yaml \
    --checkpoint checkpoints/ja_m7/best_model.pt \
    --tsv data/eval/ja_wikipron_converted.tsv --beam-size 1 --normalize-ipa --detailed

# ja_test 評価
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train/eval_g2p.py \
    --config configs/train/ja_m7.yaml \
    --checkpoint checkpoints/ja_m7/best_model.pt \
    --split test --max-samples 1000 --beam-size 1
```

### 注意事項

- M7/M4 チェックポイントは `_m4` vocab（4857 grapheme, 44 phone, 50 prosody）を使用
- M7 は `ja_m7.yaml`、M4 は `ja_m6a.yaml` で評価すること
- `ja_improved_v2_pseudo.yaml` は新しい大きい vocab を参照しているため M4/M7 評価には使用不可

## 言語

ドキュメント (`docs/`) はすべて日本語。コミットメッセージとコード内コメントは英語。
