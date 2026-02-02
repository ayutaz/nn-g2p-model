# 評価データセット生成計画（英語/日本語）

作成日: 2026-01-30

## 目的
- 英語/日本語それぞれ **既知語 5,000 / OOV 1,000** を用意し、
  精度評価（PER + ストレス/プロソディ）を安定して回す。

---

## 1. 英語（EN）

### 1.1 既知語セット（5,000）
- **ソース**: CMUdict
- **抽出条件**:
  - 単語が英字のみ（英数字混在は除外）
  - 発音が1つのものを優先
  - 頻出語優先でランダム抽出

### 1.2 OOVセット（1,000）
- **ソース候補**:
  - 人名・地名・製品名リスト
  - Wikipediaタイトル（英語）
- **条件**:
  - CMUdictに存在しない語だけを採用

### 1.3 生成フロー（案）
1. CMUdictの語彙を取得
2. 既知語5,000を抽出
3. OOV候補リストを用意してフィルタリング
4. ARPAbet→IPA変換 & ストレス分離
5. `data/eval/en_dev.tsv` / `data/eval/en_test.tsv` を作成

---

## 2. 日本語（JA）

### 2.1 既知語セット（5,000）
- **ソース候補**:
  - Sudachi辞書 / UniDic / IPADic 由来語彙
- **条件**:
  - ひらがな/カタカナ/漢字の一般語彙
  - 長すぎる複合語は除外

### 2.2 OOVセット（1,000）
- **ソース候補**:
  - 固有名詞（地名/人名/製品名）
  - 外来語（カタカナ語）
  - 新語・略語
- **条件**:
  - 形態素辞書に存在しない語だけを採用

### 2.3 生成フロー（案）
1. 日本語語彙リストを用意（辞書由来）
2. 既知語5,000を抽出
3. OOV候補リストを用意して辞書非存在を確認
4. `pyopenjtalk` で音素列 + プロソディ記号列を生成
5. `data/eval/ja_dev.tsv` / `data/eval/ja_test.tsv` を作成

---

## 3. データ形式（共通）

### 3.1 TSV形式
```
lang	grapheme	phones	prosody_or_stress	is_oov
```

### 3.2 例
```
en	HELLO	h ə l oʊ	0 1	0
ja	こんにちは。	k o N n i ch i w a	^ k o [ N n i ch i w a $	0
```

---

## 4. 実装候補（スクリプト）
- `scripts/build_eval_dataset_en.py`（CMUdict抽出）
- `scripts/build_eval_dataset_ja.py`（辞書語彙＋pyopenjtalk）
- 既存の評価スクリプト:
  - `scripts/eval_per.py`
  - `scripts/eval_prosody.py`

---

## 5. 未決定事項
- 英語OOVの語彙ソース
- 日本語OOVの語彙ソース
- 既知語/OOVの最終比率（必要なら調整）

