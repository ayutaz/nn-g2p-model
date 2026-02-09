# ニューラルG2Pモデル調査まとめ

調査日: 2026-02-07

関連ドキュメント:
- `docs/research/existing_models.md` (既存G2Pモデル／ライブラリ調査)
- `docs/research/shortlist_and_eval.md` (精度優先の短縮リストと比較評価計画)
- `docs/eval/benchmark_evaluation.md` (本モデルの客観的ベンチマーク評価)

---

## 1. 調査目的

本プロジェクトのニューラルG2Pモデルの精度改善のため、既存のニューラルG2Pモデルを網羅的に調査し、再現実装の候補を評価する。

---

## 2. 本モデルの現状（比較基準）

### 旧アーキテクチャ（ベースライン, 2-Stage学習済み）
| ベンチマーク | 性能 | 備考 |
|-------------|------|------|
| 文レベル PER | 0.41% | ※データリーク64.7%あり、真の汎化性能は不明 |
| WikiPron PER | 15.70% | ひらがな→IPA、拗音分解・母音挿入が主因 |
| SIGMORPHON 2021 WER | 58.80% | ベースライン5.20%との差が大きい |
| ja_test PER（単語レベル） | 46.66% | 漢字読み曖昧性、文脈不足 |
| Prosody F1 | 0.802 | MARINE公開版同等 |

### v2アーキテクチャ（Pre-LN+共有Decoder+6層Encoder+Joint CTC, Stage 1のみ）
| ベンチマーク | 性能 | 備考 |
|-------------|------|------|
| WikiPron PER (IPA正規化あり) | **12.91%** | beam=1, 旧15.70%から改善 |
| WikiPron PER (IPA正規化なし) | **13.91%** | beam=1 |
| 文レベル PER | 0.65% | beam=1, Stage 2未実施 |
| Prosody F1 | 0.691 | Stage 2 prosody fine-tuning未実施 |

---

## 3. 学習済みモデル公開ありのニューラルG2P

### 3.1 CharsiuG2P (ByT5)

- **方式**: ByT5ベースの多言語G2P（バイトレベル入力）
- **モデル配布**: HuggingFace (`charsiu/g2p_multilingual_byT5_*`)
- **対応言語**: 100言語（日本語含む）
- **ライセンス**: MIT

| モデル | PER (100言語平均) | WER |
|--------|------------------|-----|
| byT5_tiny_8_layers | 10.7% | 31.4% |
| byT5_tiny_12_layers | 9.8% | 28.7% |
| byT5_tiny_16_layers | 9.6% | 28.1% |
| **byT5_small** | **8.9%** | **26.1%** |

**日本語での評価結果（本プロジェクト既存調査）:**
- CPU推論 914ms/語（遅い）
- FP32 約1.1GB（大きい）
- 長音・拗音など日本語特有の誤りが多く、**不採用判定**

**Sources**: https://github.com/lingjzhu/CharsiuG2P , https://arxiv.org/abs/2204.03067

### 3.2 DeepPhonemizer

- **方式**: Transformer、CTC (Forward) / AR (Autoregressive) 選択可
- **モデル配布**: GitHub (AWS S3)
- **対応言語**: 英語（学習済み）、多言語(英独仏西、latin_ipa_forward)
- **ライセンス**: MIT
- **精度**: "state-of-the-art comparable"（具体的PER非公開）

公開モデル:
1. `en_us_cmudict_ipa_forward` — 英語(US)、IPA出力
2. `en_us_cmudict_forward` — 英語(US)、CMU出力
3. `latin_ipa_forward` — 多言語(en_uk, en_us, de, fr, es)、IPA出力

**Sources**: https://github.com/spring-media/DeepPhonemizer

### 3.3 SoundChoice G2P (SpeechBrain)

- **方式**: RNN + Transformer、セマンティック文脈による同綴異音語判別
- **モデル配布**: HuggingFace (`speechbrain/soundchoice-g2p`)
- **対応言語**: 英語のみ
- **出力**: ARPAbet
- **ライセンス**: Apache-2.0
- **学習データ**: LibriG2P (LibriSpeech Alignments + Google Wikipedia Homograph Data)
- **精度**: 非公開

**Sources**: https://huggingface.co/speechbrain/soundchoice-g2p

### 3.4 transphone

- **方式**: 辞書 + トランスデューサ + G2Pのハイブリッド
- **モデル配布**: pip自動ダウンロード (`042801_base`)
- **対応言語**: ~8,000言語（日本語含む）
- **ライセンス**: MIT
- **精度**: 教師あり言語 PER 13%、ゼロショット PER 31%

**Sources**: https://github.com/xinjli/transphone

### 3.5 NeMo BERT G2P

- **方式**: BERT非自己回帰（Token Classification）
- **モデル配布**: HuggingFace (`bene-ges/en_g2p_cmu_bert_large`, .nemo形式)
- **対応言語**: 英語のみ
- **出力**: CMU形式
- **学習データ**: CMUdict v0.07
- **ライセンス**: CC-BY-4.0

**Sources**: https://huggingface.co/bene-ges/en_g2p_cmu_bert_large

### 3.6 その他（言語特化）

| モデル | 言語 | 方式 | 配布先 |
|--------|------|------|--------|
| **g2pW** | 中国語 | BERT + 条件付き重みSoftmax | [GitHub](https://github.com/GitYCC/g2pW) |
| **g2pM** | 中国語 | ニューラル | [GitHub](https://github.com/kakaobrain/g2pM) |
| **Homo-GE2PE** | ペルシャ語 | T5 fine-tune、PER 3.98% | [GitHub](https://github.com/MahtaFetrat/Homo-GE2PE-Persian) |
| **babylon.cpp** | 英語等 | DeepPhonemizer ONNX移植 (C/C++) | GitHub |
| **Misaki** | 英語/日本語 | 辞書+ルール+ニューラルフォールバック | [GitHub](https://github.com/hexgrad/misaki) |

---

## 4. 論文のみ（モデル非公開）のニューラルG2P

### 4.1 T5G2P — **精度最高**

- **方式**: t5-base (220Mパラメータ) を文レベルデータでfine-tune、UTF-8入力
- **論文**: Interspeech 2021 / IEEE/ACM TASLP 2024

| 言語 | 文正解率 | 単語正解率 | 音素正解率 |
|------|---------|-----------|-----------|
| 英語 | 91.84% | 99.04% | **99.68%** |
| チェコ語 | 98.77% | 99.89% | **99.97%** |
| ロシア語 | - | - | 高精度と報告 |
| ドイツ語 | - | - | 高精度と報告 |

**学習データ**: 英語128k文 + チェコ語442k文の音声書き起こし（**非公開**）
**学習設定**: 50エポック、2000ステップ/エポック
**GPU**: 非公開（t5-base fine-tuneのためV100/A100×1で可能と推定）

**再現実装/再現モデル**: なし
**コード公開**: なし
**再現難易度**: 中（HuggingFace t5-baseで実装容易、データが障壁）

**Sources**: https://ieeexplore.ieee.org/document/10592637/ , https://www.isca-archive.org/interspeech_2021/rezackova21_interspeech.html

### 4.2 LatPhon — **軽量・高効率**

- **方式**: 4層 encoder-decoder Transformer, 256d, 8-head, Rotary PE, 6言語ID
- **パラメータ**: 7.5M（30MB）
- **論文**: arXiv:2509.03300 (2025年9月)

| 比較 | PER |
|------|-----|
| **LatPhon** | **3.5%** |
| ByT5ベースライン | 5.4% |
| 言語別WFST | 3.2% |

**学習データ**: ipa-dict (CC-BY-SA、**公開**)、6言語約115万語
**学習設定**: AdamW, lr=3e-4, 10k warmup, cosine decay, 100kステップ, batch=64
**GPU**: **RTX 4090×1、46分**

**再現実装/再現モデル**: なし
**コード公開**: なし（「MIT licenseで公開予定」と論文に記載）
**再現難易度**: 低（アーキテクチャ詳細が論文に全て記載、データも公開）

**Sources**: https://arxiv.org/abs/2509.03300

### 4.3 GBERT G2P — **事前学習活用**

- **方式**: BERT的自己教師あり事前学習 (Masked Grapheme Prediction) → Transformer G2Pにfine-tune/attention fusion
- **パラメータ**: ~4M (GBERT部分)
- **論文**: IEEE ICASSP 2022

**評価**: SIGMORPHON 2021 中リソース/低リソースタスクでWER/PER改善
**学習データ**: WikiPron単語リスト（事前学習）、SIGMORPHON 2021（**公開**）
**GPU**: GTX 1080×1、約6時間（事前学習）

**再現実装**: **公式コードあり** ([GitHub](https://github.com/ldong1111/GraphemeBERT), MIT)
**モデル重み**: なし（小さいので自前学習が容易と著者が明記）
**再現難易度**: 低（公式コード + 公開データ + 小モデル）

**Sources**: https://github.com/ldong1111/GraphemeBERT , https://arxiv.org/abs/2201.10716

---

## 5. 精度比較一覧

| モデル | 精度指標 | モデル公開 | コード公開 | 日本語 |
|--------|---------|----------|----------|--------|
| **T5G2P** | PER 0.32% (英語) | x | x | x（データも非公開） |
| **LatPhon** | PER 3.5% (6言語) | x | 公開予定 | x（データは公開） |
| **Homo-GE2PE** | PER 3.98% (ペルシャ語) | o | o | x |
| **CharsiuG2P** | PER 8.9% (100言語平均) | o | o | △（精度低い） |
| **DeepPhonemizer** | SOTA comparable | o | o | △（要自前学習） |
| **transphone** | PER 13% (教師あり) | o | o | o（精度不明） |
| **本モデル v2** | WikiPron PER 12.91% | - | - | o |
| 本モデル (旧) | WikiPron PER 15.70% | - | - | o |
| **GBERT** | SIGMORPHON改善 | x | o | x（要自前学習） |

---

## 6. 本プロジェクトへの適用評価

### 6.1 T5G2Pアプローチ（mT5/byT5 fine-tune）— **最も推奨**

**適合理由**:
1. 報告精度が圧倒的（英語PER 0.32%）
2. mT5/byT5は日本語含む多言語で事前学習済み → 漢字の読み分けに大きな効果が期待
3. 本プロジェクトの98万文データはT5G2P論文（英13万+チェコ44万文）を大幅に上回る
4. 文レベル学習の設計思想が本プロジェクトと完全一致
5. byT5はバイトレベル入力のため日本語トークナイズ問題なし
6. スクラッチTransformer → 事前学習済み大規模モデルは質的飛躍

**ベースモデルの公開状況**:

mT5/byT5のベースモデル（事前学習済み重み）はGoogleが公開済みで、HuggingFaceからダウンロード可能:

| モデル | HuggingFace ID | パラメータ | 日本語対応 |
|--------|---------------|-----------|-----------|
| byT5-small | `google/byt5-small` | 300M | o（バイトレベル入力） |
| byT5-base | `google/byt5-base` | 580M | o |
| mT5-small | `google/mt5-small` | 300M | o（SentencePiece） |
| mT5-base | `google/mt5-base` | 580M | o |

※ 公開されていないのは「G2Pタスクにfine-tuneした重み」（T5G2P論文の成果物）のみ。
ベースモデルは公開済みのため、本プロジェクトのデータで独自にfine-tuneすることで同等のアプローチを再現可能。

**必要リソース**:
- ベースモデル: `google/mt5-small` (300M) or `google/byt5-small` (300M)
- GPU: T4×1〜4、半日〜1日
- データ: `ja_sentence_train.tsv` (98万文、既存)
- 実装: HuggingFace `Seq2SeqTrainer` で新規スクリプト作成

**目的とメリット**:

1. **漢字読み分け精度の大幅改善**: 現モデルの最大の弱点（ja_test PER 46.66%）は漢字の読み曖昧性に起因。mT5/byT5は数兆トークンのWebテキストで事前学習済みのため、「生物」→せいぶつ/いきもの等の文脈依存の読み分けに必要な意味的文脈理解を既に持っている。これは学習データを増やすだけでは得られない質的な改善。

2. **OOV対応力の向上**: 事前学習で見た語彙知識を活用し、学習データにない語への汎化が改善される。

3. **外部ベンチマーク精度の改善見込み**:

| ベンチマーク | 現在 | 期待改善 | 根拠 |
|-------------|------|---------|------|
| WikiPron PER | 15.70% | 5-10% | T5G2P英語PER 0.32% |
| SIGMORPHON WER | 58.80% | 10-30% | 事前学習によるIPA変換能力向上 |
| ja_test PER | 46.66% | 10-20% | 漢字読み分け能力の大幅改善 |

4. **TTS品質への波及効果**: 漢字誤読の減少がそのままTTS音声品質の向上につながる。

**リスク・トレードオフ**:
- 推論速度低下: 300Mパラメータは現モデルより大きく、推論が遅くなる
- ONNX export: HuggingFace T5のONNX変換は追加作業が必要
- プロソディ統合: 現在のdual-stream（音素+プロソディ同時予測）アーキテクチャとの統合設計が必要
- 効果不確定: 日本語G2Pは英語と異なり形態素解析的な知識が重要で、T5の事前学習がどこまで効くかは検証が必要

#### 推論速度問題の解決策

300Mパラメータモデルをそのまま推論に使うと速度が低下する。以下の3案で対処可能。

**案A: Teacher-Student（疑似ラベル生成）— 最も推奨**

byT5をオフラインの教師モデルとしてのみ使い、推論時は既存の軽量モデルを維持する方法:

1. byT5-small を G2Pデータで fine-tune（オフライン、学習時のみ使用）
2. fine-tune済みbyT5で大量テキストの高品質な音素ラベルを生成（疑似ラベル）
3. 既存の軽量 `G2PModel` をその高品質ラベルで再学習

| | 学習時 | 推論時 |
|--|--------|--------|
| モデル | byT5 (300M) | 既存G2PModel (数十M) |
| 速度 | 遅くてOK | **現在と同じ速度** |
| プロソディ | - | **既存dual-streamをそのまま維持** |

メリット:
- 推論アーキテクチャを一切変更せず、学習データの質だけを改善できる
- ONNX exportの問題がない
- プロソディのdual-streamアーキテクチャをそのまま維持
- 本プロジェクトには既に `scripts/data/generate_pseudo_labels.py` がある
- byT5の恩恵（漢字読み分け能力）を推論コスト増なしで現モデルに転移可能

実装ステップ:
1. `google/byt5-small` をダウンロード
2. `ja_sentence_train.tsv` で G2P fine-tune スクリプトを作成・実行
3. fine-tune済みモデルで新規テキスト（Wikipedia等）の疑似ラベルを大量生成
4. 疑似ラベルデータで既存 `G2PModel` を再学習
5. 既存評価パイプラインで精度検証

**案B: 知識蒸留（Knowledge Distillation）**

fine-tune済みbyT5の出力確率分布を、小さいモデルの学習時にソフトターゲットとして使用。案Aより精度は高い可能性があるが、蒸留用の学習ループを別途実装する必要があり複雑。

**案C: 量子化 + ONNX最適化**

byT5自体をINT8量子化 + ONNX + TensorRTで高速化し、推論にも使う。T5のONNX変換やTensorRT対応は手間がかかるため、案A/Bが不十分な場合の代替。

### 6.2 LatPhonアプローチ — **補完的に有効**

**適合理由**:
1. 既存 `G2PModel` と構造が近く、改変が小さい
2. Rotary PEの導入で位置エンコーディングを改善
3. 軽量（7.5M params）で学習・推論が高速
4. 単語レベルベンチマーク（WikiPron/SIGMORPHON）の改善に直結

**限界**:
- 単語レベル・ラテン文字向け設計のため、日本語文レベルG2Pへの直接効果は限定的
- プロソディ予測は対象外

### 6.3 GBERTアプローチ — **効果限定的**

**適合理由**:
1. 公式コードあり、再現確実
2. 自己教師あり事前学習で文字表現を改善

**限界**:
- 本プロジェクトは既に98万文の大規模教師ありデータがあり、事前学習の追加効果は小さい（GBERTは主に低〜中リソースで効果を発揮）

---

## 7. NVIDIA NeMo G2Pフレームワーク

NeMo は G2P 学習フレームワークとして以下を提供:
- **ByT5 G2P**: ByT5ベースのtext-to-textモデル
- **G2P-Conformer CTC**: Conformerエンコーダ＋線形デコーダ（ByT5の約1/20パラメータ）

文レベル入力対応、同綴異音語処理可能。日本語対応は未確認。

**Sources**: https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/tts/g2p.html

---

## 8. 参考文献

- Zhu et al., "ByT5 model for massively multilingual grapheme-to-phoneme conversion", Interspeech 2022
- Řezáčková et al., "T5G2P: Using Text-to-Text Transfer Transformer for Grapheme-to-Phoneme Conversion", Interspeech 2021
- Řezáčková et al., "T5G2P: Text-to-Text Transfer Transformer Based Grapheme-to-Phoneme Conversion", IEEE/ACM TASLP 2024
- LatPhon, arXiv:2509.03300, 2025
- Dong et al., "Neural Grapheme-to-Phoneme Conversion with Pre-trained Grapheme Models", IEEE ICASSP 2022
- Ashby et al., "Results of the Second SIGMORPHON Shared Task on Multilingual Grapheme-to-Phoneme Conversion", 2021
