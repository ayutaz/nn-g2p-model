# 評価スクリプト仕様

作成日: 2026-01-30
更新日: 2026-02-02

## 1. eval_per.py

### 用途
- PER（Phoneme Error Rate）を計算する。

### 入力
- TSV（ヘッダ付き）
- デフォルト列: `phones`

### 使い方
```
python scripts/eval_per.py --ref data/eval/en_test.tsv --hyp data/eval/en_hyp.tsv
```

uv利用時:
```
uv run python scripts/eval_per.py --ref data/eval/en_test.tsv --hyp data/eval/en_hyp.tsv
```

### オプション
- `--ref-col` / `--hyp-col`: 列名指定

---

## 2. eval_prosody.py

### 用途
- プロソディ記号のF1を計算する。

### 入力
- TSV（ヘッダ付き）
- デフォルト列: `prosody_or_stress`

### 使い方
```
python scripts/eval_prosody.py --ref data/eval/ja_test.tsv --hyp data/eval/ja_hyp.tsv
```

uv利用時:
```
uv run python scripts/eval_prosody.py --ref data/eval/ja_test.tsv --hyp data/eval/ja_hyp.tsv
```

### オプション
- `--ref-col` / `--hyp-col`: 列名指定
- `--symbols`: 記号セット（デフォルト: `^$?_#[]`）

---

## 3. eval_stress.py

### 用途
- 英語ストレス列の誤り率を計算する。

### 入力
- TSV（ヘッダ付き）
- デフォルト列: `prosody_or_stress`

### 使い方
```
python scripts/eval_stress.py --ref data/eval/en_test.tsv --hyp data/eval/en_hyp.tsv
```

uv利用時:
```
uv run python scripts/eval_stress.py --ref data/eval/en_test.tsv --hyp data/eval/en_hyp.tsv
```

### オプション
- `--ref-col` / `--hyp-col`: 列名指定

---

## 4. 入力TSV共通仕様
```
lang	grapheme	phones	prosody_or_stress	is_oov
```

- `phones`: 空白区切りトークン
- `prosody_or_stress`: 空白区切りトークン
- `is_oov`: `0` or `1`

---

## 5. ベースライン一括実行

### 用途
- 辞書/pyopenjtalk準拠のベースライン評価をまとめて実行する。

### 使い方
```
python scripts/run_baseline_eval.py
```

uv利用時:
```
uv run python scripts/run_baseline_eval.py
```

### 出力
- `docs/eval/baseline_results.md`

---

## 6. ニューラルベースライン一括実行

### 用途
- g2p_en / OpenPhonemizer / marine を使ったベースライン評価を実行する。

### 使い方
```
python scripts/run_neural_baseline_eval.py
```

uv利用時:
```
uv run python scripts/run_neural_baseline_eval.py
```

### 出力
- `docs/eval/neural_baseline_results.md`
- `docs/eval/marine_failures.tsv`（marine失敗語がある場合）
