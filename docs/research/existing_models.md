# 既存G2Pモデル／ライブラリ調査（英語・日本語中心）

調査日: 2026-01-23

関連ドキュメント: `docs/research/shortlist_and_eval.md`

## 目的
日本語・英語対応のG2Pモデル候補を把握するため、既存の公開モデル／ライブラリを整理する。

---

## 英語向け（モデル／ライブラリ）

### g2p_en (Kyubyong)
- **方式**: 数字/通貨の正規化 → POSによる異綴同音語の判定 → CMU辞書参照 → OOVはニューラルで推定
- **出力**: ARPAbet（ストレス付き）
- **ライセンス**: Apache-2.0
- **実装**: Python
- **Source**: https://github.com/Kyubyong/g2p

### G2P with Stress (NikiPshg)
- **方式**: CMU辞書参照 → 2段モデル（音素生成→ストレス付与）
- **出力**: ARPAbet
- **Source**: https://huggingface.co/NikiPshg/g2p_with_stress

### DeepPhonemizer (PyPI: g2p-phonemizer)
- **方式**: deep learningベースの多言語G2P
- **特徴**: 少ないコードでカスタム学習可能 / TTS向けを明記
- **ライセンス**: MIT
- **Source**: https://pypi.org/project/g2p-phonemizer/

### OpenPhonemizer
- **方式**: DeepPhonemizerベースのIPA phonemizer
- **特徴**: espeak互換を目指す設計 / 英語サポート / Alpha扱い
- **ライセンス**: BSD-3-Clause Clear
- **Source**: https://pypi.org/project/openphonemizer/

### Phonetisaurus
- **方式**: OpenFstベースのG2P学習・評価ツールキット
- **特徴**: G2Pモデルの学習・評価・推論用スクリプト／C++バイナリを含む
- **ライセンス**: BSD-3-Clause
- **Source**: https://github.com/AdolfVonKleist/Phonetisaurus

### Sequitur G2P
- **方式**: Joint-Sequence Models に基づく学習型G2P
- **ライセンス**: GPLv2
- **Source**: https://www-i6.informatik.rwth-aachen.de/web/Software/g2p.html

---

## 日本語向け（前処理／G2P周辺）

### OpenJTalk
- **位置づけ**: 日本語TTSシステム
- **ライセンス**: Modified BSD
- **Source**: https://open-jtalk.sourceforge.net/

### pyopenjtalk
- **位置づけ**: OpenJTalkのPythonラッパー
- **特徴**: g2pで音素列/カナを返却可能
- **ライセンス**: MIT（pyopenjtalk）
- **Source**: https://pypi.org/project/pyopenjtalk/

### jpreprocess
- **位置づけ**: OpenJTalk前処理をRustで再実装した日本語TTS向け前処理
- **Source**: https://github.com/jpreprocess/jpreprocess

### KyTea
- **位置づけ**: 形態素分割 + POS + 読み推定
- **特徴**: 未知語の読み推定に対応 / SVM・ロジスティック回帰の分類器ベース
- **ライセンス**: Apache-2.0
- **Source**: https://www.phontron.com/kytea/

### jpn_g2p
- **位置づけ**: 日本語G2P＋数値変換のスクリプト集
- **特徴**: PhonetisaurusによるG2P学習パイプライン
- **Source**: https://github.com/lilasaba/jpn_g2p

---

## 多言語G2P（英語・日本語を含み得る）

### CharsiuG2P (ByT5)
- **方式**: Transformerベースの多言語G2P（100言語）
- **特徴**: 言語コードプレフィックス必須 / CJKは外部トークナイズが必要
- **ライセンス**: MIT
- **Source**: https://github.com/lingjzhu/CharsiuG2P

### ByT5 multilingual G2P（論文）
- **方式**: ByT5ベースの大規模多言語G2P
- **特徴**: 約100言語のデータで学習 / byte-level入力がmT5より良いと報告
- **Source**: https://www.isca-archive.org/interspeech_2022/zhu22_interspeech.html

### transphone
- **方式**: 多言語G2P + 音素トークナイザ
- **特徴**: Glottolog登録 7,546言語を対象 / 辞書・トランスデューサ・G2Pのハイブリッド
- **ライセンス**: MIT
- **Source**: https://github.com/xinjli/transphone

### LatPhon
- **方式**: 7.5MパラメータTransformer（英語＋ロマンス系5言語）
- **特徴**: ipa-dictでPER 3.5% / 30MBメモリと報告
- **Source**: https://arxiv.org/abs/2509.03300

---

## 次の調査ステップ（精度優先の比較のため）
- 同一評価データ（英語/日本語）でのPER/WER比較
- 出力音素体系（ARPAbet/IPA/独自）の統一
- ライセンス整理（GPL回避が必要か）
- 日本語は「形態素解析＋辞書＋補完モデル」の設計前提を確認
