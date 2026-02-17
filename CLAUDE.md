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

## 現状サマリ（2026-02-17）

### ベストモデル: M9（Prosody F1 改善 + `e i → e:` 評価正規化）

M9 は M8 の `e:` 問題（phones-prosody 不整合）を修正し Prosody F1 を大幅改善。さらに `normalize_ipa.py` に `e i → e:` 正規化を追加し、pyopenjtalk の `e i` 出力と WikiPron の `eː`（= `e:`）を公平に比較可能にした。

| ベンチマーク | M8 | M9 | 変化 | 備考 |
|-------------|-----|-----|------|------|
| WikiPron PER (IPA正規化あり) | **2.18%** | **2.17%** | ≈同等 | 26,251サンプル |
| WikiPron WER | 10.33% | **10.25%** | -0.08pp | |
| ja_test PER | 0.29% | **0.28%** | -0.01pp | 1,000サンプル |
| ja_test Prosody F1 | 0.819 | **0.834** | **+1.5%** | 目標 > 0.80 **達成** |

**注意**: M8 旧 PER 4.33% / M9 旧 PER 4.32% は `e i → e:` 正規化なしの値。現行正規化（`e i → e:` 含む）で M8=2.18%, M9=2.17%。

**`e i → e:` 正規化の背景:**
- pyopenjtalk は えい を `e i` として ~98% 出力する（システム上の慣例）
- WikiPron は えい を `eː` = `e:` として記録（言語学的に正しい: えい = [eː]）
- `normalize_ipa.py` の `_merge_long_vowels()` に `e i → e:` ルールを追加し、ref/hyp 両方に適用
- これにより ~1,891 件の `e: → i` ミスマッチが解消 → PER 4.33% → **2.18%**

**M9 の改善ポイント:**
- Prosody F1 が 0.819 → **0.834** に大幅改善（phones-prosody 整合率 100% の効果）
- WikiPron PER は M8 と同等（2.17% vs 2.18%）
- `e:` トークンはモデルから出力されないが、評価正規化で公平に比較可能

### M10a の結果（不採用）

M10a（M9 resume + 177k 疑似ラベル + R-Drop alpha=0.3）は M9 から劣化し不採用。

| ベンチマーク | M9 | M10a | 変化 |
|-------------|-----|------|------|
| WikiPron PER | **2.17%** | 2.38% | +0.21pp 劣化 |
| ja_test Prosody F1 | **0.834** | 0.820 | -0.014 劣化 |

主因: 177k 疑似ラベルのノイズ（`h → w` 混同 270→563 件に急増）。M5 でも同じ 177k データで全指標劣化した前例あり。

### 公開モデルとの比較（WikiPron 26,251語, beam=1, 現行 normalize_ipa）

| モデル | パラメータ数 | PER | WER | 推論速度 |
|--------|------------|-----|-----|---------|
| **M9** | **23M** | **2.17%** | **10.25%** | - |
| M8 | 23M | 2.18% | 10.33% | - |
| CharsiuG2P | 300M | 7.36% | 34.95% | 127 w/s |

M9 は CharsiuG2P に対し 13分の1 のパラメータ数で PER 3.4倍良好。

### 重要ファイルパス

| 用途 | パス |
|------|------|
| M9 チェックポイント | `checkpoints/ja_m9/best_model.pt` |
| M9 config | `configs/train/ja_m9.yaml` |
| M9 prosody vocab | `configs/vocab/ja_prosody_or_stress_m8.txt` |
| M10a config (不採用) | `configs/train/ja_m10a.yaml` |
| M10a チェックポイント (不採用) | `checkpoints/ja_m10a/best_model.pt` |
| M8 チェックポイント | `checkpoints/ja_m8/best_model.pt` |
| M8 config | `configs/train/ja_m8.yaml` |
| M8 phone vocab | `configs/vocab/ja_phones_m8.txt` |
| M7 チェックポイント | `checkpoints/ja_m7/best_model.pt` |
| M7 config | `configs/train/ja_m7.yaml` |
| M4 チェックポイント | `checkpoints/ja_improved_v2_pseudo/best_model.pt` |
| M4 評価用 config | `configs/train/ja_m6a.yaml`（M4 vocab を参照） |
| WikiPron 生データ | `data/eval/ja_wikipron.tsv` |
| WikiPron 変換済み（M8用） | `data/eval/ja_wikipron_converted.tsv` |
| IPA正規化 | `scripts/data/normalize_ipa.py` |
| WikiPron変換 | `scripts/data/convert_wikipron.py` |
| マイルストーン結果 | `docs/eval/milestone_results.md` |
| CharsiuG2P比較 | `scripts/eval/benchmark_charsiug2p.py` |
| 改善提案 | `docs/improvement/post_m4_improvement_proposals.md` |
| 長母音マージスクリプト | `scripts/data/merge_long_vowels.py` |

### 評価コマンド

```bash
# WikiPron 評価（M8/M9 共通）
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train/eval_g2p.py \
    --config configs/train/ja_m9.yaml \
    --checkpoint checkpoints/ja_m9/best_model.pt \
    --tsv data/eval/ja_wikipron_converted.tsv --beam-size 1 --normalize-ipa --detailed

# ja_test 評価（M9）
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train/eval_g2p.py \
    --config configs/train/ja_m9.yaml \
    --checkpoint checkpoints/ja_m9/best_model.pt \
    --split test --max-samples 1000 --beam-size 1

# WikiPron 評価（M8）
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train/eval_g2p.py \
    --config configs/train/ja_m8.yaml \
    --checkpoint checkpoints/ja_m8/best_model.pt \
    --tsv data/eval/ja_wikipron_converted.tsv --beam-size 1 --normalize-ipa --detailed

# ja_test 評価（M8）
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train/eval_g2p.py \
    --config configs/train/ja_m8.yaml \
    --checkpoint checkpoints/ja_m8/best_model.pt \
    --split test --max-samples 1000 --beam-size 1
```

### 注意事項

- M8 は `_m8` phone vocab（46 tokens: M4 の 44 + `e:` + `o:`）を使用。prosody vocab は M4 と共通（`e:` / `o:` なし）
- M9 は `_m8` phone vocab + `_m8` prosody vocab（52 tokens: M4 の 50 + `e:` + `o:`）を使用
- M8/M9 は M7 チェックポイントから resume する設計。phone/prosody embedding 層は vocab サイズに自動拡張される
- M7/M4 チェックポイントは `_m4` vocab（4857 grapheme, 44 phone, 50 prosody）を使用
- **M7 の WikiPron 評価時は `e:` / `o:` を含まない TSV を使うこと**（M7 vocab にないため `<unk>` になる）
- `ja_improved_v2_pseudo.yaml` は新しい大きい vocab を参照しているため M4/M7/M8 評価には使用不可
- `data/eval/ja_wikipron_converted.tsv` は M8 用（`e:` / `o:` 含む）。M7 評価には `convert_wikipron.py` で再変換後 `e:` → `e e`, `o:` → `o o` に展開が必要

### 今後の改善方向（M10 以降）

PER 2.17% を基準に、さらなる改善を目指す:

**試行済み（不採用）:**
- ~~M10a（resume + 177k 疑似ラベル + R-Drop）~~: PER 2.38%、Prosody F1 0.820 に劣化。177k 疑似ラベルのノイズ（`h/w` 混同）が主因

**未試行:**
1. **疑似ラベル品質改善**: 177k 疑似ラベルの `h/w` ノイズをフィルタリング or 教師モデル再学習後に再生成
2. **MLM 事前学習 + ゼロから学習**: Wikipedia 100k-300k 文で MLM 事前学習 → ゼロから学習。Prosody F1 後退リスクあり
3. **R-Drop 単体**: 177k 疑似ラベルなしで R-Drop のみ追加（M9 resume + 20k 疑似ラベル据え置き）
4. **反復自己学習**: M9 自身の予測で疑似ラベルを生成し再学習（外部教師モデル依存を排除）

## 言語

ドキュメント (`docs/`) はすべて日本語。コミットメッセージとコード内コメントは英語。
