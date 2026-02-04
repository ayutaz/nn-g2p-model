# 日本語G2Pモデル学習レポート

## 概要

日本語Grapheme-to-Phoneme (G2P) モデルの精度改善に向けた実験記録。Transformer encoder-decoder アーキテクチャを使用し、音素（phones）とプロソディ（prosody）を同時に予測するdual-streamモデル。

## ターゲット

| 項目 | 現状 | 目標 |
|------|------|------|
| **PER** | 3.45% | 2.5%以下 |
| **Prosody F1** | 0.913 | 0.93以上 |
| **モデルサイズ** | ~26M params (FP16: 52MB) | 50MB以下 |
| **デバイス** | - | iPhone 13以上 (Neural Engine) |

---

## 実験一覧

### 1. ベースラインモデル群

#### 1.1 ja_medium (初期ベースライン)
- **構成**: enc6+dec6, d_model=384, nhead=6, ff=1536
- **学習データ**: 約248,700サンプル
- **損失重み**: phones=1.0, prosody=0.5
- **その他**: label_smoothing=0.1, dropout=0.15
- **結果**: PER ~4%, Prosody F1 ~0.90

#### 1.2 ja_improved (改良ベースライン)
- **変更点**:
  - 学習データを300kに拡張
  - prosody_weight=0.5維持
  - epochs=100, early_stopping patience=10
- **結果**:
  - **PER: 3.45%** (1070/30981)
  - **Prosody F1: 0.913**
- **考察**: データ量増加で改善したが、目標には未達

---

### 2. アーキテクチャ比較実験

#### 2.1 CTC vs Autoregressive (AR)

| モデル | 構成 | PER | 備考 |
|--------|------|-----|------|
| ja_medium (AR) | enc6+dec6 | ~4% | ベースライン |
| ja_medium_ctc | CTC head | 高い | AR比で劣る |

**考察**: CTCはシンプルだが、日本語G2Pではautoregressiveデコーダが優位。音素間の依存関係をモデル化できるため。

#### 2.2 RoPE (Rotary Position Embedding) 検証

| モデル | 位置エンコーディング | 結果 |
|--------|---------------------|------|
| ja_medium | Sinusoidal | ベースライン |
| ja_medium_rope | RoPE | 同等〜やや劣る |
| ja_medium_norope | Sinusoidal (確認) | ベースラインと同等 |

**考察**: G2Pタスクでは系列長が短い（単語レベル）ため、RoPEの利点が発揮されにくい。標準的なsinusoidalで十分。

---

### 3. 精度改善実験

#### 3.1 Focal Loss導入

**目的**: 難しいサンプル（漢字多読み語）への重点学習

**実装**:
```python
class FocalLoss:
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    gamma = 2.0  # focusing parameter
```

**設定** (`ja_focal_only.yaml`):
- focal_loss: enabled=true, gamma=2.0
- prosody_weight: 0.5 → 0.3 (音素精度優先)
- カリキュラム学習: 無効

**結果**: 学習中...

#### 3.2 カリキュラム学習

**目的**: 易しい→難しいデータの段階的学習

**フェーズ設計**:
1. Epoch 1-30: ひらがな/カタカナのみ
2. Epoch 31-60: + 短い漢字語
3. Epoch 61+: 全データ

**問題発覚**:
- 第1フェーズ（kana_only）でval_lossが改善しなくなり早期終了
- validationデータが全データを含むため、kana_onlyモデルでは漢字単語のlossが高止まり
- patience=15で早期終了 → epoch 16で全モデル停止

**教訓**:
- カリキュラム学習と早期終了の併用には注意が必要
- validationデータもカリキュラムに合わせてフィルタリングするか、フェーズ切り替え時にearly stoppingカウンターをリセットする必要がある

#### 3.3 レイヤー数削減（モバイル最適化）

| 構成 | パラメータ数 | FP16サイズ | INT8サイズ |
|------|-------------|-----------|-----------|
| enc6+dec6 | ~26M | ~52MB | ~20MB |
| enc4+dec4 | ~14M | ~28MB | ~11MB |
| enc4+dec3 | ~12M | ~24MB | ~9MB |
| enc6+dec4 | ~20M | ~40MB | ~15MB |

**結果**: `ja_focal_enc4dec4` 学習中...

---

### 4. データ品質改善ツール

#### 4.1 曖昧漢字クリーニング (`scripts/data/clean_ambiguous.py`)

**機能**:
- 140以上の多読み漢字を定義（生、行、下など）
- 曖昧度スコア計算
- 短い曖昧語の除去/フラグ付け

**使用例**:
```bash
python scripts/data/clean_ambiguous.py \
    -i data/train/ja_train_300k.tsv \
    -o data/train/ja_train_cleaned.tsv \
    -m remove_short_ambiguous
```

#### 4.2 データ拡張 (`scripts/data/augment_data.py`)

**機能**:
- 読み仮名ヒント挿入: 「生花」→「生花（せいか）」
- カタカナ⇔ひらがな変換
- 正規化バリエーション

#### 4.3 カタカナ正規化 (`scripts/data/normalize_katakana.py`)

**機能**:
- ヴ系→ブ系変換（ヴァイオリン→バイオリン）
- 外来語発音正規化（オプション）

---

## 進行中の実験

### 現在学習中のモデル

| モデル | GPU | 構成 | 特徴 |
|--------|-----|------|------|
| ja_focal_only | GPU 0 | enc6+dec6 | Focal Loss + prosody_weight=0.3 |
| ja_focal_enc4dec4 | GPU 1 | enc4+dec4 | 小型モデル + Focal Loss |

### 次のステップ

1. 学習完了後の評価
2. 量子化比較（FP16 vs INT8）
3. データクリーニング適用後の再学習
4. 最適構成の選定

---

## エラー分析（ベースライン）

### 統計
- 音素エラー: 314/4800 samples (6.5%)
- **97.1%が漢字を含む単語**でエラー
- 84.1%が既知語（OOVではない）
- 1-2文字の短い単語がエラーの87%

### 主要エラーパターン

1. **音読み/訓読み混同** (最多)
   - 生花: せいか→いくはな
   - 定義: ていぎ→さだよし

2. **特殊読み・熟字訓**
   - 煙管: キセル→えんかん
   - 祝詞: のりと→しゅくし

3. **複合語の音変化**
   - 三輪車: さんりんしゃ→みわぐるま

---

## 環境情報

- **GPU**: 4x Tesla T4 (15GB)
- **フレームワーク**: PyTorch 2.x
- **学習データ**: OpenJTalkラベル 約248,700サンプル
- **評価データ**: dev 1,200 / test 4,800 サンプル

---

## 参考コマンド

```bash
# 学習
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train/train_g2p.py \
    --config configs/train/ja_focal_only.yaml

# 評価
uv run python scripts/train/eval_g2p.py \
    --config configs/train/ja_focal_only.yaml \
    --checkpoint checkpoints/ja_focal_only/best_model.pt \
    --split test

# 量子化比較
uv run python scripts/export/compare_quantization.py \
    -c configs/train/ja_focal_only.yaml \
    -k checkpoints/ja_focal_only/best_model.pt \
    -e data/eval/ja_test.tsv \
    -o exports/
```

---

## 最終結果

### 比較表

| モデル | PER | Prosody F1 | パラメータ | FP16サイズ | 備考 |
|--------|-----|------------|-----------|-----------|------|
| **ja_improved (ベースライン)** | 3.45% | 0.913 | ~26M | ~52MB | 従来の設定 |
| **ja_focal_only** | **2.19%** | **0.920** | ~26M | ~52MB | Focal Loss + prosody_weight=0.3 |
| **ja_focal_enc4dec4** | **1.56%** | **0.932** | ~14M | ~28MB | 小型モデル + Focal Loss |

### 目標達成状況

| 指標 | 目標 | 結果 (ja_focal_enc4dec4) | 達成 |
|------|------|--------------------------|------|
| **PER** | 2.5%以下 | **1.56%** | ✅ |
| **Prosody F1** | 0.93以上 | **0.932** | ✅ |
| **モデルサイズ** | 50MB以下 | ~28MB (FP16) | ✅ |

### 改善効果

1. **Focal Loss**: 難しいサンプル（漢字多読み語）への重点学習が効果的
2. **prosody_weight=0.3**: 音素精度を優先することで PER が大幅改善
3. **小型モデル (enc4+dec4)**: 意外にも最も高精度
   - 過学習を避けられた可能性
   - より効率的な特徴学習

### 推奨設定

モバイルデプロイには **ja_focal_enc4dec4** を推奨:
- 最高精度: PER 1.56%, Prosody F1 0.932
- 小さいサイズ: ~14M params (FP16: ~28MB, INT8: ~11MB)
- iPhone 13以上で快適動作

---

*最終更新: 2026-02-04*
