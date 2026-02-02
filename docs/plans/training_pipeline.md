# 学習パイプライン設計（v1）

作成日: 2026-02-02
更新日: 2026-02-02

## 目的
- 英語/日本語のG2Pを**機械学習で精度向上**させるための最小学習パイプラインを設計する。
- 評価は既存の `data/eval/*` を基準に PER / ストレス / プロソディを比較できる状態にする。

---

## 1. 入力/出力仕様（学習用）

### 1.1 入力（grapheme）
- 英語: 英字（A-Z）+ アポストロフィ（必要なら）
- 日本語: ひらがな/カタカナ/漢字（`・`は除外）

### 1.2 出力（2ストリーム）
- **phones**: IPA 音素列（空白区切り）
- **prosody_or_stress**:
  - 英語: ストレス列（0/1/2、母音のみ）
  - 日本語: プロソディ記号列（`^$?_#[]` を含む）

※ v1では **phones と prosody/stress を別ストリーム** で学習/評価する（ESPnet準拠）。

---

## 2. データソース（学習用）

### 2.1 英語
- **辞書**: CMUdict + MFA English US ARPA
- **生成**: ARPAbet→IPA変換 + ストレス抽出
- **方針**:
  - CMUdictを主学習、MFAを追加語彙
  - 既知語/OOVで評価分離（現行の `data/eval/en_*` を評価用に固定）
  - 生成済み: `data/train/en_train.tsv` 224,442行

### 2.2 日本語
- **辞書/生成**: `pyopenjtalk` による音素/プロソディ生成
- **語彙**: `wordfreq` の上位語彙 + Sudachi分類
- **方針**:
  - `pyopenjtalk_g2p_prosody` の出力を教師信号とする
  - `・` を含む語は除外
  - 生成済み: `data/train/ja_train.tsv` 20,000行（`run_marine=True`）
  - 注記: 速度優先で 20k に制限。必要なら拡大可能。

---

## 3. 前処理（共通）
- 正規化:
  - 英語: 大文字化/不要記号の削除
  - 日本語: 記号除外（`・`など）
- 入力/出力トークン化:
  - 入力: 文字単位
  - 出力: IPA/記号のトークン単位
- vocab保存:
  - `configs/vocab/en_grapheme.txt`
  - `configs/vocab/en_phones.txt`
  - `configs/vocab/en_prosody_or_stress.txt`
  - `configs/vocab/ja_grapheme.txt`
  - `configs/vocab/ja_phones.txt`
  - `configs/vocab/ja_prosody_or_stress.txt`

---

## 4. モデル案（v1）

### 4.1 構成
- **Transformer Seq2Seq**
  - Encoder: 文字列
  - Decoder: IPA音素列
  - 追加: prosody/stress を別ヘッドで予測（多タスク）

### 4.2 規模（提案）
- Small: d_model=256, layers=4, heads=4
- Medium: d_model=384, layers=6, heads=6
- Large: d_model=512, layers=6, heads=8

→ まず Medium を基準に試す。

---

## 5. 学習/評価フロー
1. 学習データ生成（英/日）
2. vocab生成
3. 学習（言語別モデル）
4. `data/eval/*` で評価
5. 結果を `docs/eval/` に記録
6. 学習ログは **wandb** を使用（`WANDB_API_KEY` を環境変数で設定）
7. 本格学習は **T4 GPU環境** に切り替えて実行（Macは検証用）

---

## 5.1 マルチGPU（DDP）実行
- `torchrun` で 4GPU を使用（T4×4想定）
- 学習は DDP 対応済み、評価は **単一GPU（rank0）で実行**を推奨

例（英語）:
```
torchrun --nproc_per_node=4 scripts/train/train_g2p.py --config configs/train/en_small.yaml --device cuda
```

例（日本語）:
```
torchrun --nproc_per_node=4 scripts/train/train_g2p.py --config configs/train/ja_small.yaml --device cuda
```

---

## 6. 具体スクリプト
- `scripts/train/build_train_dataset_en.py`
  - 評価データ（`data/eval/en_*`）はデフォルトで除外
  - 出力: `data/train/en_train.tsv`
- `scripts/train/build_train_dataset_ja.py`
  - 評価データ（`data/eval/ja_*`）はデフォルトで除外
  - 出力: `data/train/ja_train.tsv`
- `scripts/train/build_vocab.py`
  - 出力: `configs/vocab/*.txt`
- `scripts/train/train_g2p.py`（実装済み: wandbログ対応）
- `scripts/train/eval_g2p.py`（実装済み: PER/Stress/Prosody）
- `configs/train/en_small.yaml`
- `configs/train/ja_small.yaml`

---

## 7. 次の具体タスク
1. 学習環境を T4 GPU に切り替え
2. 日本語データの拡張（必要なら）
3. 学習結果の評価値を `docs/eval/` に記録
