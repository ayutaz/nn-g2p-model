# 次の具体タスク（短期・実行計画）

作成日: 2026-01-30

## 目的
- 仕様確定済みの内容を「実装できる形」に落とし込む。
- 日本語: ESPnet準拠のプロソディ記号を評価対象にする。
- 英語: ARPAbet -> IPA変換とストレス分離を評価可能にする。
- 評価データ（既知語/OOV）を最短で用意する。

---

## 1) 日本語プロソディ記号（ESPnet準拠）

### 1.1 仕様
- 参照ロジック: ESPnetの `pyopenjtalk_prosody` と同等の出力
- 出力形式: `phones` + `prosody_symbols`
- 評価: 音素PER + プロソディ記号F1

### 1.2 実装タスク
1. ESPnetの `pyopenjtalk_prosody` 出力仕様を確認
   - 実際の記号一覧を列挙して `configs/jp_prosody_symbols.txt` に保存
   - 記号セット（ESPnet準拠）: `^`, `$`, `?`, `_`, `#`, `[`, `]`
2. `pyopenjtalk.g2p` と `extract_fullcontext` を使い、
   文字列 -> 音素列 + プロソディ記号列を出力できる関数を作成
3. 代表例（10語程度）で出力を固定し、goldとして保存

### 1.3 成果物
- `configs/jp_prosody_symbols.txt`
- `data/examples/jp_prosody_examples.tsv`
  - 例: `text<TAB>phones<TAB>prosody`

---

## 2) 英語 ARPAbet -> IPA 変換 + ストレス分離

### 2.1 仕様
- 入力: ARPAbet + stress (例: AH0, AE1)
- 出力:
  - `phones_ipa`: IPA音素列
  - `stress_seq`: 母音に対応する stress (0/1/2) の列

### 2.2 実装タスク
1. ARPAbet -> IPA 変換表を作成
   - `configs/arpabet_to_ipa.tsv` を作成
   - 形式: `ARPAbet<TAB>IPA` (例: `AH\t<IPA_SYMBOL>`)
   - ストレス数字（0/1/2）は別ストリームで扱うため、変換表は**ベース音素中心**
     （例外として AH/ER の stress 付き表記は schwa/ɚ を表現する目的で明示エントリ可）
   - 拡張記号の初期方針（ドラフト）:
     - `R` -> `ɹ`（米語想定）
     - `AX` -> `ə`, `AXR` -> `ɚ`
     - `IX` -> `ɨ`, `UX` -> `ʊ`
     - `DX` -> `ɾ`, `NX` -> `ɾ̃`, `Q` -> `ʔ`
     - `EL/EM/EN` -> `l̩/m̩/n̩`（音節主音）
2. ストレス分離ルールを決める
   - 例: `AE1` -> phone=AE, stress=1
   - 非母音は stress 無し
3. 代表例（20語程度）で変換を固定し、goldとして保存

### 2.3 成果物
- `configs/arpabet_to_ipa.tsv`
- `data/examples/en_arpabet_to_ipa.tsv`
  - 例: `word<TAB>arpabet<TAB>ipa<TAB>stress`

---

## 3) 評価データ設計（既知語/OOV）

### 3.1 仕様
- 初期規模: 各言語 既知語 5,000 / OOV 1,000
- 形式: TSV
- 列: `lang`, `grapheme`, `phones`, `prosody_or_stress`, `is_oov`

### 3.2 英語データ作成手順
1. 既知語: CMUdictから5,000語を抽出
2. OOV: CMUdictに存在しない語を1,000語用意
   - ドメイン語彙（人名/地名/製品名）などから抽出
   - CMUdictにないことをチェックして確定
3. ARPAbet -> IPA変換し `phones` を作成
4. ストレス列を作成

### 3.3 日本語データ作成手順
1. 既知語: 形態素辞書由来の語彙から5,000語抽出
2. OOV: 固有名詞・外来語・新語から1,000語作成
   - 既存辞書に含まれないことをチェック
3. pyopenjtalkで音素列とプロソディ記号列を生成

### 3.4 成果物
- `data/eval/en_dev.tsv` / `data/eval/en_test.tsv`
- `data/eval/ja_dev.tsv` / `data/eval/ja_test.tsv`

---

## 4) 評価スクリプト（最小）

### 4.1 必要機能
- PER計算（Levenshtein距離）
- 英語ストレス一致率
- 日本語プロソディ記号F1

### 4.2 成果物
- `scripts/eval_per.py`
- `scripts/eval_prosody.py`

---

## 5) 進行順（最短ルート）
1. 日本語プロソディ記号の仕様確定と出力例作成
2. 英語ARPAbet -> IPA変換表を確定
3. 既知語/OOV評価データを作成
4. 評価スクリプトで指標を回す

---

## 6) 未決定だが早期に必要なもの
- 英語のARPAbet -> IPA変換表（詳細）
- 日本語のOOV語彙の具体ソース
- 既知語/OOVの比率調整（精度が安定しない場合）
