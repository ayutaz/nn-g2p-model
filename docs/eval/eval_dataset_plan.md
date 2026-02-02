# 評価データセット生成計画（英語/日本語）

作成日: 2026-01-30
更新日: 2026-02-02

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
  - **MFA English US ARPA dictionary**（CC BY 4.0）
  - 代替: CMUdict（hold-out運用）
- **条件**:
  - 既知語と **語彙を重複させない**
  - **真のOOV**は「MFA辞書にあるがCMUdictにない語」
  - 速度優先の場合は **CMUdict hold-out** を採用
- **決定**: 原則は **MFA辞書OOV** を使用（必要なら hold-out に切替）

### 1.3 生成フロー（案）
1. CMUdictの語彙を取得
2. `wordfreq` の英語語彙を使って頻出語を優先抽出
3. 既知語5,000を抽出
4. OOV 1,000は **MFA辞書から抽出（CMUdict非掲載語）** または hold-out
5. ARPAbet→IPA変換 & ストレス分離
6. `data/eval/en_dev.tsv` / `data/eval/en_test.tsv` を作成

---

## 2. 日本語（JA）

### 2.1 既知語セット（5,000）
- **ソース**: `wordfreq` の日本語トップ語彙
- **条件**:
  - ひらがな/カタカナ/漢字（`々`/長音記号含む）
  - Sudachiで **is_oov=False** の単語のみ採用
  - 長すぎる複合語は除外（長さ上限を設定）
  - `・`（中黒）は除外（marine互換性のため）

### 2.2 OOVセット（1,000）
- **ソース**: `wordfreq` の日本語トップ語彙
- **条件**:
  - Sudachiで **is_oov=True** の単語のみ採用
  - 追加で「複数トークンに分割される語」をOOV扱いにできる（速度確保用）
  - ひらがな/カタカナ/漢字の語彙に限定
  - `・`（中黒）は除外（marine互換性のため）

### 2.3 生成フロー（案）
1. `wordfreq` の語彙を取得
2. Sudachiで is_oov を判定し、既知語/OOV を抽出
3. `pyopenjtalk` で音素列 + プロソディ記号列を生成
4. `data/eval/ja_dev.tsv` / `data/eval/ja_test.tsv` を作成

補足:
- marineベースライン評価を安定させたい場合は `--require-marine` で
  marine実行に失敗する語彙を除外する。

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
- `scripts/build_eval_dataset_ja.py`（wordfreq＋Sudachi＋pyopenjtalk）
- 既存の評価スクリプト:
  - `scripts/eval_per.py`
  - `scripts/eval_prosody.py`

---

## 5. 未決定事項
- 英語の「辞書外OOV」語彙ソース（Wikipedia/固有名詞リスト等）
- 既知語/OOVの最終比率（必要なら調整）
