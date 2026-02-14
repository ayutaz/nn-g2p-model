# 日本語G2Pモデル改善計画

## 背景と課題

現状のWikiPron PER 15.70%に対し、CharsiuG2P（WikiPron PER ~8.9%）を超える精度を目標とする。

### 主な課題
- Post-LN（`norm_first=False`）で学習安定性が低い
- Dual decoderでパラメータを浪費（~9.5M重複）→ encoderが浅い（4層のみ）
- Greedy decodeのみ（長さ制約・ビームサーチなし）
- IPA体系の不一致（~2-5% PER分）
- 文レベル学習 vs 単語レベル評価のドメインミスマッチ
- Encoderが事前学習なし（from scratch）

### モバイルデプロイ制約
- モデルサイズ ≤ 25Mパラメータ
- Unity Sentis 2.5対応

## 目標
- WikiPron PER < 8.9% → **達成済み（3.43%）**
- パラメータ数 ≤ 25M
- Unity Sentis 2.5対応（ONNX opset 15）

## アーキテクチャ改善

### Pre-LN化
全TransformerEncoderLayer/TransformerDecoderLayerに`norm_first=True`を適用。学習安定性の向上。

### 共有デコーダ
dual decoder（phone_decoder + prosody_decoder）を単一の共有decoderに統合。~9.5Mパラメータ節約。ストリーム別のembedding + LayerNorm + Linear headは維持。

### Encoder深化
共有decoderで節約した分をencoderに再投資。4層→6層に増強。

### Conformerスタイル畳み込み（オプション）
Encoder層にdepthwise separable convolutionモジュールを追加。ローカルパターンの捕捉に有効。

### Joint CTC/Attention学習
CTCヘッドを追加し、CTC lossとAttention lossの加重和で学習。デプロイ時にCTC高速モードと自己回帰高品質モードを選択可能。

## 学習改善

### IPA正規化
ref/hyp双方に同じ正規化を適用し、体系の差を排除。拗音分解（ky→k y等）、無声化母音正規化、促音統一。

### ビームサーチ
beam_size=5, length_penalty=1.0, max_len_ratio=3.0による推論品質向上。

### 混合データ学習
単語レベル（30%）+ 文レベル（70%）の混合学習でドメインミスマッチを解消。

### Scheduled Sampling
teacher forcingの代わりにモデル自身の予測を確率的に使用。反復生成エラーの軽減。

### R-Drop正則化
同一入力に対してドロップアウトマスク違いで2回forward、KL divergenceを最小化。

### Encoder事前学習
Masked Character Predictionで日本語文字の事前学習表現を獲得。

### Knowledge Distillation
ByT5-small教師モデルからの知識蒸留。疑似ラベル生成+蒸留学習。

## デプロイ戦略

### デュアルモード
- CTC高速モード: Encoder 1回のforward pass + argmax + collapse（<50ms目標）
- 自己回帰高品質モード: Encoder + Decoder loop（<500ms目標）

### ONNXエクスポート
3つのONNXモデルに分割:
1. encoder.onnx: 入力→共有表現
2. ctc_heads.onnx: 共有表現→CTC出力
3. decoder_step.onnx: 1ステップのデコード

### Sentis FP16量子化
~22M params → FP32: ~88MB → FP16: ~44MB

## Sentis 2.5対応状況

| 機能 | 対応状況 | 備考 |
|------|---------|------|
| Opset 7-15 | ✅ | Opset 15でエクスポート |
| LayerNormalization | ✅ | 全バックエンド |
| MatMul, Softmax, Gemm | ✅ | Attention分解後に動作 |
| Conv 1D/2D/3D | ✅ | Conformer畳み込みOK |
| Gather (Embedding) | ✅ | 全バックエンド |
| Attention演算子 | ❌ | MatMul+Softmax+Reshapeに分解 |
| QuantizeLinear/DequantizeLinear | ❌ | Sentis内部APIで量子化 |

## ロードマップ

| Phase | 工数 | WikiPron PER目標 | 実績PER | パラメータ数 | 状態 |
|-------|------|-----------------|---------|-------------|------|
| Phase 0: IPA正規化 | 0.5日 | ~11-13% | **3.43%** | 変更なし | **完了（正規化バグ修正で大幅改善）** |
| Phase 1: ビームサーチ+長さ制約 | 1日 | ~9-11% | - | 変更なし | コード実装済 |
| Phase 2: Pre-LN+共有decoder+深encoder | 2-3日 | ~7-9% | **12.91%** | ~22M | **学習完了** |
| Phase 3: 混合学習+scheduled sampling | 2日 | ~5-7% | **10.47%** | ~22M | **M1で実施済** |
| Phase 4: Encoder事前学習 | 3-4日 | ~4-6% | - | ~22M | 未着手 |
| Phase 5: Knowledge Distillation | 4-5日 | ~3-5% | **9.96%→3.43%** | ~22M | **M3+M4で実施済 + IPA正規化修正** |
| Phase 6: Unity Sentisデプロイ | 2日 | - | - | FP16: ~44MB | コード実装済 |

※ Phase 0のIPA正規化修正はPhase 5(M4)の評価に適用。モデル自体はM4のまま、正規化バグ修正で9.96%→3.43%に改善。

### Phase 2 実績詳細 (2026-02-07)

- **アーキテクチャ**: Pre-LN + 共有Decoder + 6層Encoder + Joint CTC (22Mパラメータ)
- **学習設定**: 3x T4 DDP, batch_size=128, lr=1e-3, AMP, Focal Loss (gamma=2.0)
- **学習結果**: 18 epoch完了 (best at epoch 18, val_loss=0.0061)、VRAM ~13GB/GPU
- **WikiPron PER**: 12.91% (IPA正規化あり, beam=1) / 13.91% (正規化なし)
- **ja_test**: PER 0.65%, Prosody F1 0.691 (Stage 1のみ、Stage 2未実施)
- **ベースライン比**: WikiPron PER 15.70%→13.91% (改善)、ja_test PER 0.41%→0.65% (Stage 2未実施のため劣化)
- **目標との差**: 目標7-9%に対し12.91%。Phase 3（混合データ学習）での追加改善が必要
