# 精度優先の短縮リストと比較評価計画（英語・日本語）

調査日: 2026-01-25

## 1. 精度優先の短縮リスト（英語）

### OpenPhonemizer（DeepPhonemizerベース）
- **概要**: espeak互換のIPA phonemizer。DeepPhonemizerをベースにしたモデルで、OpenPhonemizerは英語対応・Alphaステータス。デフォルトで組み込み辞書をロードし、サイズ増（~100MB）と引き換えに高速化。オートリグレッシブ（AR）モデルも提供され、READMEでは「より高精度だがやや遅い」と説明。訓練スクリプトにバグがあったため性能劣化に注意という警告もある。
- **出力**: IPA
- **ライセンス**: BSD-3-Clause Clear（依存ライブラリにLGPL等が含まれる旨の注意あり／モデル重みは別ライセンスの可能性）
- **課題/注意点**:
  - Alpha扱いで英語のみ対応。
  - 組み込み辞書により配布サイズとメモリが増える。
  - README上でARモデルの品質に注意喚起があるため、精度評価が必須。
  - 依存ライセンスとモデル重みのライセンス確認が必要。
- **Sources**: https://github.com/NeuralVox/OpenPhonemizer , https://pypi.org/project/openphonemizer/

### DeepPhonemizer
- **概要**: TransformerベースのG2Pライブラリ。Forward (CTC) と Autoregressive (AR) の2系統を選択可能で、前者は高速・安定、後者はやや高精度。辞書やバッチ推論で高速化する設計。
- **出力**: 学習データ依存（例はIPA）
- **ライセンス**: MIT
- **課題/注意点**:
  - Forward/ARの選択が必要（精度優先ならARが候補）。
  - 言語追加には学習データと学習手順が必要。
- **Sources**: https://github.com/spring-media/DeepPhonemizer

### G2P with Stress (NikiPshg)
- **概要**: CMU辞書を先に参照し、未知語は2段Transformerで音素生成→ストレス付与。BPEトークナイザ利用を明記。ARPAbet出力。
- **出力**: ARPAbet（ストレス付き）
- **ライセンス**: MIT（Hugging Faceモデルカード）
- **課題/注意点**:
  - 2段モデル構成で推論が2段になる。
  - CMU辞書に依存するため、辞書外語彙（OOV）の品質評価が必須。
- **Sources**: https://huggingface.co/NikiPshg/g2p_with_stress

### g2p_en (Kyubyong)
- **概要**: 数字/通貨の正規化 → POSで異綴同音語（heteronym）を判定 → CMU辞書参照 → OOVはニューラル推定。v2.0でTensorFlow依存を削除し、NumPy推論に変更。
- **出力**: ARPAbet（ストレス付き）
- **ライセンス**: Apache-2.0
- **課題/注意点**:
  - POSタグ推定の誤りが異綴同音語の精度に影響し得る。
  - OOVはニューラル推定のため、別途精度評価が必要。
  - NLTKリソース（tagger, cmudict）の取得が前提。
- **Sources**: https://github.com/Kyubyong/g2p

### Phonetisaurus
- **概要**: OpenFstベースのWFST G2Pツールキット。学習・評価・推論のためのスクリプトとC++バイナリを提供。OpenFst 1.6+ が必要。
- **出力**: 学習データ依存（任意）
- **ライセンス**: BSD-3-Clause
- **課題/注意点**:
  - OpenFst環境の構築が必須。
  - 学習用辞書データの準備と学習パイプラインの整備が前提。
- **Sources**: https://github.com/AdolfVonKleist/Phonetisaurus

### 参考: LatPhon（英語＋ロマンス系6言語）
- **概要**: 7.5MパラメータTransformer。ipa-dictでPER 3.5%・約30MBメモリと報告。
- **出力**: IPA
- **課題/注意点**:
  - 日本語は対象外。
- **Sources**: https://arxiv.org/abs/2509.03300

---

## 2. 精度優先の短縮リスト（日本語）

### OpenJTalk / pyopenjtalk
- **概要**: OpenJTalkは日本語TTSシステム（Modified BSD）。pyopenjtalkはOpenJTalkのPythonラッパーで、g2pは「phoneme or kana」を返せるAPIを提供。
- **出力**: 音素 or カナ（pyopenjtalk.g2pの `kana` パラメータ）
- **課題/注意点**:
  - OpenJTalk/HTS/辞書など複数コンポーネントのライセンス確認が必要。
  - G2P評価の正解表記（音素/カナ/アクセント）を先に確定する必要。
- **Sources**: https://sourceforge.net/projects/open-jtalk/files/Open%20JTalk/open_jtalk-1.11/ , https://r9y9.github.io/pyopenjtalk/pyopenjtalk.html

### jpreprocess
- **概要**: OpenJTalk前処理をRustで再実装。OpenJTalkと同等のフルコンテキストラベルを目指すが、一部（特殊助動詞や数値読みなど）に差分があると明記。
- **出力**: フルコンテキストラベル
- **ライセンス**: BSD-3-Clause
- **課題/注意点**:
  - OpenJTalkとの差分が評価基準に影響する可能性。
  - 辞書生成や辞書形式の準備が必要（Mecab辞書そのままでは不可）。
- **Sources**: https://github.com/jpreprocess/jpreprocess

### KyTea
- **概要**: 形態素分割 + POS + 読み推定。SVM/ロジスティック回帰の点推定モデル。未知語読み推定が可能。
- **出力**: 読み推定（発音）
- **ライセンス**: Apache-2.0（本体）
- **課題/注意点**:
  - 付属のデフォルトモデルは「キーボード入力に基づく発音推定」で、実際の音韻と異なる可能性。
  - モデル配布は事前許可が必要（再配布不可と明記）。
- **Sources**: https://www.phontron.com/kytea/

### CharsiuG2P (ByT5)
- **概要**: 100言語対応の多言語G2P。CJKは外部トークナイズ必須。言語コード接頭辞が必要。`.generate()`が便利だが推論速度低下に注意と明記。
- **出力**: IPA（モデル設定依存）
- **ライセンス**: MIT
- **課題/注意点**:
  - 日本語は単語分割が前提（外部トークナイザ必須）。
  - 言語コード接頭辞の付与が必須。
  - `.generate()`は推論を遅くする可能性。
- **Sources**: https://github.com/lingjzhu/CharsiuG2P

### jpn_g2p
- **概要**: 日本語G2P＋数値変換。Phonetisaurusを使ったWFST学習パイプライン。
- **出力**: 学習データ依存（任意）
- **課題/注意点**:
  - Python 2.7環境、JProcessing、espeak、Phonetisaurusが必要。
  - 日本語発音辞書の自前生成が前提（Wiktionaryスクレイピングやespeak転写など）。
- **Sources**: https://github.com/lilasaba/jpn_g2p

---

## 3. 比較評価計画（精度優先）

### 3.1 評価対象
- **英語**: OpenPhonemizer / DeepPhonemizer / G2P with Stress / g2p_en / Phonetisaurus
- **日本語**: OpenJTalk/pyopenjtalk / jpreprocess / KyTea / CharsiuG2P / jpn_g2p

### 3.2 入力正規化（統一ルール）
- 英語は数字・通貨・記号の正規化が精度に直結（g2p_enが内蔵の正規化を実施）。
- 日本語は「単語分割」が精度に直結（CharsiuG2Pは外部トークナイズ必須）。

### 3.3 出力表記の統一
- **英語**: ARPAbet ↔ IPA の相互変換が必要（g2p_en / G2P with Stress はARPAbet、OpenPhonemizer / DeepPhonemizerはIPA）。
- **日本語**: 音素・カナ・アクセントのどれを正解とするかを先に確定する（pyopenjtalk.g2pは音素/カナを切替可能）。

### 3.4 評価データ設計（例）
- **英語**: CMUdict語彙を既知語セット、固有名詞・新語をOOVセットとして分離評価。
- **日本語**: 形態素解析辞書語彙を既知語セット、固有名詞・外来語・新語をOOVセットとして分離評価。

### 3.5 評価指標
- **PER**（Phoneme Error Rate）を基本指標とする。
- アクセントを扱う場合は**アクセント誤り率**などを追加。

---

## 4. 評価計画における課題（横断）

1) **音素体系の非互換**
- ARPAbetとIPAの変換ルール整備が必須。

2) **日本語の分かち書き依存**
- 形態素解析器の違いがG2P精度に直結するため、基準となる解析器を固定する必要。

3) **アクセント表記の差**
- pyopenjtalkは音素/カナを返すが、アクセント付き出力を評価対象にするかは要決定。

4) **ライセンスと再配布**
- OpenPhonemizerは依存ライセンスやモデル重みの確認が必要。KyTeaはモデル再配布に許可が必要。

5) **多言語モデルの入力要件**
- CharsiuG2Pは言語コード接頭辞と外部トークナイズが必須。

---

## 5. 参考リンク（一次情報）
- OpenPhonemizer: https://github.com/NeuralVox/OpenPhonemizer
- DeepPhonemizer: https://github.com/spring-media/DeepPhonemizer
- g2p_en: https://github.com/Kyubyong/g2p
- G2P with Stress: https://huggingface.co/NikiPshg/g2p_with_stress
- Phonetisaurus: https://github.com/AdolfVonKleist/Phonetisaurus
- OpenJTalk: https://sourceforge.net/projects/open-jtalk/
- pyopenjtalk docs: https://r9y9.github.io/pyopenjtalk/pyopenjtalk.html
- jpreprocess: https://github.com/jpreprocess/jpreprocess
- KyTea: https://www.phontron.com/kytea/
- CharsiuG2P: https://github.com/lingjzhu/CharsiuG2P
- jpn_g2p: https://github.com/lilasaba/jpn_g2p
- LatPhon: https://arxiv.org/abs/2509.03300
