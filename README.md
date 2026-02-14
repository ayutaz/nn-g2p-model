# nn-g2p-model

日本語・英語対応のニューラル Grapheme-to-Phoneme (G2P) モデル。Transformer encoder-decoder で音素とプロソディ/ストレスを同時に予測する dual-stream アーキテクチャ。

## 特徴

- **Dual-stream Transformer**: 音素とプロソディ/ストレスを同時予測する encoder-decoder アーキテクチャ
- **日本語・英語対応**: 言語別のボキャブラリとデータパイプライン
- **文レベル・単語レベル混合学習**: 文脈を考慮した高精度な変換
- **Knowledge Distillation**: ByT5 教師モデルから軽量生徒モデルへの知識蒸留
- **ONNX エクスポート対応**: 推論用の量子化・最適化エクスポート

## 精度（WikiPron 日本語ベンチマーク）

| Milestone | WikiPron PER | ja_test PER | Prosody F1 | 手法 |
|-----------|:------------:|:-----------:|:----------:|:-----|
| ベースライン | 15.70% | 0.41% | 0.802 | Focal Loss 2-stage |
| v2 | 12.91% | 0.65% | 0.691 | Pre-LN + 共有Decoder + Joint CTC |
| M1 | 10.47% | 0.37% | 0.773 | 文+単語混合データ学習 |
| M3 | 10.76% | - | - | ByT5 教師モデル |
| **M4** | **3.43%** | **0.34%** | **0.784** | 疑似ラベル KD + IPA正規化修正 |
| M5 | 10.43% | 0.80% | 0.741 | 拗音分解vocab + 大規模疑似ラベル（不採用） |
| M6-A | 9.96% | 0.59% | 0.753 | 分解データ + M4 Resume（不採用） |

※ WikiPron PER はIPA正規化適用後の値。M4の9.96%→3.43%改善は評価パイプラインの正規化バグ修正（拗音分解・撥音異音・長無声母音）による。

## クイックスタート

### 環境構築

Python 3.13 以上が必要です。

```bash
uv sync
```

### 学習

```bash
# 日本語
python scripts/train/train_g2p.py --config configs/train/ja_improved_v2_pseudo.yaml

# 英語
python scripts/train/train_g2p.py --config configs/train/en_small.yaml
```

`--device cpu|cuda|mps`、`--max-samples N`、`--epochs N` でオーバーライド可能。

### 評価

```bash
python scripts/train/eval_g2p.py \
    --config configs/train/ja_improved_v2_pseudo.yaml \
    --checkpoint checkpoints/ja_improved_v2_pseudo/model.pt \
    --split dev
```

### ONNX エクスポート

```bash
python scripts/export/export_onnx.py \
    --config configs/train/ja_improved_v2_pseudo.yaml \
    --checkpoint checkpoints/ja_improved_v2_pseudo/model.pt
```

## モデルアーキテクチャ

- **Encoder**: Transformer 6 層（Pre-LN, `norm_first=True`）
- **Dual Decoder**: 音素用 + プロソディ/ストレス用（共有デコーダモード対応）
- **Joint CTC**: CTC 補助損失による安定学習
- **Focal Loss**: クラス不均衡対応（per-class alpha 対応）
- **Knowledge Distillation**: ByT5 教師モデルからの疑似ラベル蒸留
- **パラメータ数**: ~22M（`d_model=384, nhead=6, ff=1536`）

## データ形式

TSV 5 カラム:

| カラム | 説明 | 例 |
|--------|------|-----|
| `lang` | 言語コード | `ja`, `en` |
| `grapheme` | 書記素（入力テキスト） | `東京` |
| `phones` | IPA 音素（スペース区切り） | `t o o k y o o` |
| `prosody_or_stress` | プロソディ/ストレス記号 | `^ _ _ $ # _ _`（日本語）、`0 1 2`（英語） |
| `is_oov` | OOV フラグ | `0` or `1` |

## プロジェクト構成

```
nn-g2p-model/
├── configs/
│   ├── train/          # 学習設定 YAML（ja_improved_v2_pseudo.yaml 等）
│   └── vocab/          # ボキャブラリファイル（言語別）
├── scripts/
│   ├── train/          # 学習・評価スクリプト
│   │   ├── train_g2p.py        # メイン学習スクリプト
│   │   ├── eval_g2p.py         # 評価スクリプト
│   │   ├── g2p_utils.py        # モデル定義・ユーティリティ
│   │   └── build_vocab.py      # ボキャブラリ構築
│   ├── data/           # データ前処理・疑似ラベル生成
│   └── export/         # ONNX エクスポート・量子化
├── data/
│   ├── train/          # 学習データ TSV
│   └── eval/           # 評価データ TSV
├── docs/               # 設計文書・評価レポート（日本語）
├── tests/              # テストスイート
└── checkpoints/        # 学習済みモデル
```

## 学習設定

YAML コンフィグで全パラメータを管理。主要設定項目:

```yaml
model:
  d_model: 384
  nhead: 6
  num_encoder_layers: 6
  num_decoder_layers: 4
  shared_decoder: true
  joint_ctc: true

train:
  batch_size: 128
  lr: 3.0e-4
  focal_loss:
    enabled: true
    gamma: 2.0
  kd:
    pseudo_label_tsv: data/train/ja_pseudo_teacher.tsv
    alpha: 0.2
```

## テスト

```bash
# 全テスト
python -m pytest tests/ -v

# ユニットテスト
python -m pytest tests/test_g2p_utils.py -v

# スモークテスト（エンドツーエンド）
python -m pytest tests/test_train_eval_smoke.py -v
```

## ドキュメント

`docs/` 配下に詳細ドキュメントがあります（すべて日本語）。

- [ドキュメント目次](docs/README.md)
- [マイルストーン別評価結果](docs/eval/milestone_results.md)
- [要件定義](docs/specs/requirements.md)
- [改善計画](docs/plans/next_steps.md)

## 環境変数

| 変数 | 用途 | 備考 |
|------|------|------|
| `WANDB_API_KEY` | Weights & Biases 連携 | wandb 有効時に必須 |
| `WORLD_SIZE` | DDP 分散学習 | マルチ GPU 時に設定 |
| `RANK` | DDP プロセスランク | マルチ GPU 時に設定 |
| `MASTER_ADDR` | DDP マスターアドレス | マルチ GPU 時に設定 |
| `MASTER_PORT` | DDP マスターポート | マルチ GPU 時に設定 |
| `LOCAL_RANK` | DDP ローカルランク | マルチ GPU 時に設定 |

`.env` ファイルは `load_env()` で自動読み込みされます。
