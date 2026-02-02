# 学習モデルの初期評価結果（sanity check）

作成日: 2026-02-02

## 1. 実行条件（Run A）
- **config**: `configs/train/en_small.yaml` / `configs/train/ja_small.yaml`
- **override**: `--max-samples 2000 --epochs 1`
- **評価**: dev から `--max-samples 200`
- **デバイス**: Mac（MPS）
- **出力**: `outputs/en_hyp_dev.tsv` / `outputs/ja_hyp_dev.tsv`

## 2. 結果（Run A / dev 200件）
### 英語
- PER: **3.769854** (4652/1234)
- Stress Error Rate: **0.362525**
- Stress Accuracy: **0.637475**

### 日本語
- PER: **7.079340** (9012/1273)
- Prosody F1: **0.448105** (P=0.350215, R=0.621951)

## 3. 実行条件（Run B）
- **config**: `configs/train/en_small.yaml` / `configs/train/ja_small.yaml`
- **override**: `--max-samples 5000 --epochs 2`
- **評価**: dev から `--max-samples 500`
- **デバイス**: Mac（MPS）
- **出力**: `outputs/en_hyp_dev.tsv` / `outputs/ja_hyp_dev.tsv`

## 4. 結果（Run B / dev 500件）
### 英語
- PER: **0.368655** (1162/3152)
- Stress Error Rate: **0.318805**
- Stress Accuracy: **0.681195**

### 日本語
- PER: **1.108604** (3685/3324)
- Prosody F1: **0.447767** (P=0.343568, R=0.642684)

## 5. 備考
- どちらも**学習パイプラインの動作確認**を目的とした小規模・短期間の結果。
- 精度は今後、**学習データ拡張・epoch増加**で改善予定。
