# M4以降の改善提案書

## 1. M4時点のエラー分析サマリ

### 1.1 現状の評価結果（M7ベストモデル, 2026-02-14）

| メトリクス | 目標 | M7実績 | 差分 |
|-----------|------|--------|------|
| WikiPron PER (IPA正規化あり) | < 8.9% | **3.45%** | **達成済（-5.45pp）** |
| ja_test PER | < 1% | 0.28% | **達成済** |
| Prosody F1 | > 0.80 | **0.807** | **達成済（+0.007）** |

**注**: M7はM4ベースにConformer + クラス別Focal Loss + Prosody重み増加で Prosody F1 を 0.784→0.807 に改善。WikiPron PER は IPA正規化バグ修正適用後の値。**全目標達成。**

### 1.2 WikiPron PER (3.45%) エラー内訳（M7, 正規化修正後）

総エラー: 6,337 / 183,696 ref phones（挿入 1,485, 削除 564, 置換 4,288）

| # | Confusion | 件数 | PER寄与 | 根本原因 |
|---|-----------|------|---------|----------|
| 1 | e → i | 1,915 | 1.04% | 長母音 `e e` → 二重母音 `e i` の混同 |
| 2 | o → u | 1,097 | 0.60% | 長母音 `o o` → `o u` の混同 |
| 3 | eps → u | 651 | 0.35% | 残存（一部の無声化長母音パターン） |
| 4 | n → del | 513 | 0.28% | モデルエラー |
| 5 | y → N | 510 | 0.28% | モデルエラー |

**注**: 旧最大ボトルネックだった `y → del`（8,386件、4.39%）は IPA正規化修正（Cʲ→Cy 超音分解 + Cy+i→Ci 異音除去）で完全に解消。`w → N`（1,299件）、`m → N`（541件）も正規化修正で解消済み。残りは真のモデルエラーが中心。

### 1.3 Prosody F1 (0.784) 記号別内訳

| 記号 | F1 | 説明 |
|------|-----|------|
| ^ | 0.997 | 文頭（問題なし） |
| $ | **0.692** | **文末（最弱、全体F1を大きく引き下げ）** |
| _ | 0.784 | 通常ピッチ |
| # | 0.776 | アクセント句境界 |
| [ | 0.792 | アクセント上昇開始 |
| ] | 0.768 | アクセント下降終了 |

**最大のボトルネック**: `$`（文末記号）のF1=0.692が全体を引き下げている。原因は、(1) サンプルあたり1回のみ出現するクラス不均衡、(2) 長さ不一致時の位置ずれによる検出失敗、(3) `</s>`直前トークンとして自己回帰エラーの蓄積を受けやすい。

---

## 2. 改善提案一覧

### ~~M5-A: 音素ボキャブラリ分解（拗音修正）~~ → 解決済み（IPA正規化修正で対応）

| 項目 | 内容 |
|------|------|
| **状態** | **不要（正規化修正で解決）** |
| **旧期待PER改善** | -2.0 〜 -3.0pp |
| **実際の改善** | -6.53pp（9.96% → 3.43%）※正規化修正全体 |

**経緯**: 当初は拗音合成トークン（`ky`等）のボキャブラリ分解が最大のボトルネックと考えられていたが、根本原因は **IPA正規化パイプラインのバグ** だった。`_strip_diacritics()` が `ʲ`/`ʷ` を意味なく削除していたため、WikiPron の `kʲ` が正しく `k y` に分解されなかった。

**解決**: `normalize_ipa.py` に以下の修正を実施:
1. `Cʲ→Cy` / `Cʷ→Cw` 超音分解（Step 3.5/3.6）
2. `Cy+i→Ci` 異音パラタル化除去（後処理）
3. `n+coronal→N` / `m+labial→N` 撥音異音正規化（後処理2）
4. `ɰ̃→N`, `ŋ→N`, `ɨ→u` マッピング追加

これにより `y→del`（8,386件）、`w→N`（1,299件）、`m→N`（541件）が全て解消。ボキャブラリ変更は不要。

---

### M5-B: 疑似ラベルデータ10倍拡張（20k → 100-200k語）

| 項目 | 内容 |
|------|------|
| **影響度** | 高い |
| **工数** | 1日 |
| **リスク** | 低 |
| **期待PER改善** | -0.3 〜 -0.6pp |
| **期待Prosody改善** | なし |

**課題**: M4では20,202語の疑似ラベルのみ使用。`data/pretrain/ja_wiki_words_clean.txt`には57,474語あり、Wikipedia抽出でさらに多くを得られる。20k語で0.51ppの改善が確認されており、データプール未活用。

**解決策**: 疑似ラベルを100-200k語に拡大。KD alphaを0.2→0.3に増加。信頼度フィルタリング（`--min-confidence -2.0`）で品質担保。

**`generate_pseudo_labels.py` 高速化オプション（実装済み）**:

| オプション | 説明 | 効果 |
|-----------|------|------|
| `--max-new-tokens N` | 生成トークン数上限（0=`--max-output-len`使用）。ByT5バイトレベルでも単語G2Pなら80で十分 | ~6x高速化 |
| `--fp16` | BF16/FP16推論。BF16対応GPUならBF16、そうでなければFP16に変換 | ~2x高速化 |
| `padding="longest"` | バッチ内最長までパディング（旧: `max_length`まで）。常に有効 | ~2-3x高速化 |
| `output_scores`条件付き | `--min-confidence > 0`の場合のみスコア計算を有効化 | ~1.1x高速化 |

**合計推定効果**: 20-30x高速化。177k語を4GPU並列で約30分で完了可能。

**実行コマンド（最適化版）**:
```bash
# 事前に4分割済み: data/pretrain/ja_wiki_words_chunk_{00..03}.txt
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i uv run python scripts/data/generate_pseudo_labels.py \
        --model-dir checkpoints/teacher_byt5/best \
        --text-file data/pretrain/ja_wiki_words_chunk_0${i}.txt \
        --output data/train/ja_pseudo_chunk_0${i}.tsv \
        --batch-size 256 --beam-size 1 --max-new-tokens 80 --fp16 \
        --device cuda &
done
wait
```

**後処理（チャンク結合 + 分解）**:
```bash
head -1 data/train/ja_pseudo_chunk_00.tsv > data/train/ja_pseudo_teacher_expanded.tsv
for f in data/train/ja_pseudo_chunk_0{0,1,2,3}.tsv; do
    tail -n+2 "$f" >> data/train/ja_pseudo_teacher_expanded.tsv
done
python scripts/data/decompose_palatalized.py \
    --input data/train/ja_pseudo_teacher_expanded.tsv \
    --output data/train/ja_pseudo_teacher_expanded_decomposed.tsv
```

**変更対象ファイル**:
- `scripts/data/extract_wiki_words.py` — `--max-words 500000`で再実行
- `scripts/data/generate_pseudo_labels.py` — 高速化オプション追加済み（`--max-new-tokens`, `--fp16`, `padding="longest"`, 条件付き`output_scores`）
- `configs/train/ja_improved_v2_pseudo.yaml` — `kd.alpha: 0.3`と新TSVパスを更新

---

### ~~M5-C: プロソディ重み増加 + クラス別Focal Loss~~ → M7で実施済み・目標達成

| 項目 | 内容 |
|------|------|
| **状態** | **完了（M7で実施、Prosody F1 0.807 達成）** |
| **影響度** | 高い |
| **工数** | 1-2日 |
| **リスク** | 低 |
| **実際のProsody改善** | **+0.023 (0.784 → 0.807)** |

**課題**: 現在の`prosody_weight=0.3`ではプロソディに勾配信号の約23%しか配分されない（`0.3 / (1.0 + 0.3)`）。`$`記号はサンプルあたり1回のみ出現するクラス不均衡が特に深刻。

**解決策**:
1. `prosody_weight`を0.3→0.7に増加
2. `FocalLoss`をクラス別alpha重みに対応するよう拡張（現在はスカラーのみ）
3. `$`に3.0、`]`に2.0の高重みを設定

**FocalLossコード変更**:
```python
# FocalLoss.__init__:
if alpha is not None:
    if isinstance(alpha, (list, torch.Tensor)):
        self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float))
    else:
        self.alpha = alpha

# forward:
if self.alpha is not None:
    if isinstance(self.alpha, torch.Tensor):
        alpha_t = self.alpha[targets]  # (N,)
        focal_loss = alpha_t * focal_loss
    else:
        focal_loss = self.alpha * focal_loss
```

**Config追加**:
```yaml
focal_loss:
  enabled: true
  gamma: 2.0
  prosody_class_weights:
    "$": 3.0
    "]": 2.0
    "#": 1.5
```

**変更対象ファイル**:
- `scripts/train/g2p_utils.py` — `FocalLoss`クラスのalpha拡張
- `scripts/train/train_g2p.py` — config読み込みとクラス重みマッピング
- `configs/train/ja_improved_v2_pseudo.yaml` — `loss_weights.prosody_or_stress: 0.7`、focal_loss設定追加

---

### M5-D: Encoder MLM事前学習（既存ロードマップPhase 4）

| 項目 | 内容 |
|------|------|
| **影響度** | 中〜高 |
| **工数** | 3-4日 |
| **リスク** | 低 |
| **期待PER改善** | -0.5 〜 -1.0pp |
| **期待Prosody改善** | +0.005 |

**課題**: 既存ロードマップのPhase 4がスキップされたままになっている。エンコーダはランダム初期化のまま。4,857トークンの書記素ボキャブラリ（大部分が漢字）には自己教師あり事前学習で学習可能な構造的パターンが存在する。`pretrain_encoder.py`は実装済みだが未使用。

**解決策**: BERT形式のMasked Character Prediction（15%マスキング: 80% [MASK], 10% ランダム, 10% 保持）でWikipedia日本語1-5M文を使ってエンコーダを事前学習。

**コマンド**:
```bash
python scripts/train/pretrain_encoder.py \
    --config configs/train/ja_improved_v2_pseudo.yaml \
    --text-file data/pretrain/ja_wiki_sentences.txt \
    --epochs 20 --batch-size 256
```

**変更対象ファイル**:
- `data/pretrain/` — Wikipedia日本語1-5M文の抽出
- `scripts/train/pretrain_encoder.py` — 既存スクリプトをそのまま使用
- `configs/train/ja_improved_v2_pseudo.yaml` — `train.pretrained_encoder`パスを追加

---

### ~~M5-E: Conformer有効化~~ → M7で実施済み

| 項目 | 内容 |
|------|------|
| **状態** | **完了（M7で実施）** |
| **影響度** | 中 |
| **工数** | 低（config変更のみ） |
| **リスク** | 中 |
| **実際のPER改善** | ±0（Prosodyに寄与、PERは同等） |

**課題**: `ConformerConvModule`は`g2p_utils.py`に実装済み（418-439行）だが、全configで`conformer: false`のまま無効化されている。Depthwise separable convolutionは拗音コンテキストや母音調和のローカルパターン検出に有効。

**解決策**: エンコーダ層でConformerを有効化。カーネルサイズ15（日本語単語は短いため31から縮小）。

**Config変更**:
```yaml
model:
  conformer: true
  conformer_kernel: 15
```

25Mパラメータ制約内に収めるため、`dim_feedforward: 1280`への縮小が必要な場合あり（Conformerで各エンコーダ層あたり約1Mパラメータ追加、6層で約6M）。

**変更対象ファイル**:
- `configs/train/ja_improved_v2_pseudo.yaml` — conformer有効化設定

---

### M5-F: 学習レシピ改善（R-Drop + 長期学習 + CTC重み調整）

| 項目 | 内容 |
|------|------|
| **影響度** | 中 |
| **工数** | 低（config変更のみ） |
| **リスク** | 低 |
| **期待PER改善** | -0.2 〜 -0.4pp |
| **期待Prosody改善** | なし |

**課題**: R-Drop正則化（`train_g2p.py` 584-600行で実装済み）とScheduled Sampling（436-439行で実装済み）が`r_drop_alpha=0.0`で無効のまま。M4はepoch 12でval_loss飽和（0.0043）により停止されたが、PER（argmax指標）はloss飽和後も改善し続ける可能性がある。

**解決策**:
- R-Drop有効化: `r_drop_alpha: 0.5`（dropout masks間で一貫した予測を強制、未知語への汎化向上）
- 学習延長: 100 epochsに拡大、`patience: 25`
- CTC重み増加: 0.3→0.4（CTCの単調アライメント制約で挿入/削除を削減）

**Config変更**:
```yaml
train:
  epochs: 100
  r_drop_alpha: 0.5
  loss_weights:
    phones: 1.0
    prosody_or_stress: 0.3
    ctc: 0.4  # 旧: 0.3
  early_stopping:
    patience: 25  # 旧: 15
  scheduler:
    warmup_steps: 200
    min_lr: 1.0e-7
```

**変更対象ファイル**:
- `configs/train/ja_improved_v2_pseudo.yaml` — 上記設定変更

---

### M5-G: 反復自己学習ループ

| 項目 | 内容 |
|------|------|
| **影響度** | 中 |
| **工数** | 3-5日 |
| **リスク** | 中 |
| **期待PER改善** | -0.5 〜 -1.0pp |
| **期待Prosody改善** | +0.01 〜 +0.02 |

**課題**: M4はByT5教師からのワンショット蒸留。ByT5教師自体のPERは10.64%であり、プロソディ情報は生成しない（疑似ラベルのprosodyフィールドは空）。一方、生徒モデル（M4）はドメイン内データで教師を上回っており（ja_test PER 0.34% vs ByT5の1.22%）、音素とプロソディの両方を予測できる。

**解決策**: 生徒モデル自身を疑似ラベル生成に使用。greedy・beam search・CTCの3デコードモードの一致フィルタで高品質なラベルのみ採用。2-3ラウンド反復。

**アルゴリズム**:
```
for round in 1..3:
    1. 現在のベストモデルで100k+未ラベル語をデコード
    2. greedy == beam == CTCの一致フィルタで品質担保
    3. フィルタ済み疑似ラベル（プロソディ含む）を学習データに統合
    4. 前回のベストチェックポイントから再学習
```

**変更対象ファイル**:
- `scripts/data/generate_self_labels.py`（新規）— 生徒モデルの3デコードモード一致フィルタリング
- 学習ループのオーケストレーションスクリプト

---

## 3. 既存ロードマップとの対応関係

既存ロードマップ（`docs/improvement/model_improvement_plan.md`）のPhase 0-6との対応:

| 既存Phase | 状態 | M5提案との対応 |
|-----------|------|---------------|
| Phase 0: IPA正規化 | コード実装済 | 評価時に適用済み |
| Phase 1: ビームサーチ+長さ制約 | コード実装済 | M4評価でbeam=5適用済み |
| Phase 2: Pre-LN+共有Decoder+深Encoder | **学習完了** (12.91%) | M1/M4アーキテクチャに組込み済み |
| Phase 3: 混合学習+Scheduled Sampling | **部分実施**（混合学習はM1/M4で使用、Scheduled Samplingは未使用） | **M5-F**でScheduled Sampling有効化 |
| Phase 4: Encoder事前学習 | **スキップ（未実施）** | **M5-D**がこのPhaseの直接的な実装 |
| Phase 5: Knowledge Distillation | **部分実施**（M3/M4でByT5 KD実施） | **M5-B**でスケールアップ、**M5-G**で自己学習に拡張 |
| Phase 6: Unity Sentisデプロイ | コード実装済 | M5精度改善の対象外 |

**重要な発見**: Phase 4（Encoder MLM事前学習）はM1からM3/M4に直接進んだ際に完全にスキップされた。M5-Dがこのギャップを埋める。

**既存ロードマップにない新規提案**:
- **M5-A**: ボキャブラリ分解 — 元計画では想定されていなかったデータ/ボキャブラリレベルの修正
- **M5-C**: クラス別プロソディ重み付け — 元のProsody Fine-tuningよりターゲットを絞ったアプローチ
- **M5-E**: Conformer — 元計画ではオプション扱いで未実施
- **M5-G**: 反復自己学習 — 元のワンショットKDを超える拡張

---

## 4. 推奨実行順序と期待される累積効果

### 実行フェーズ

```
Phase 1（M5基盤）: A + B + C を同時並行
  ├── A: ボキャブラリ分解（データ前処理）
  ├── B: 疑似ラベル拡張（データ生成）
  └── C: プロソディ重み + クラス別FocalLoss（コード修正）

Phase 2（M5学習）: D + E + F を統合した単一学習ラン
  ├── D: MLM事前学習済みエンコーダをロード
  ├── E: Conformer有効化
  └── F: R-Drop + 長期学習 + CTC重み調整

Phase 3（M5+）: G を最終仕上げとして実行
  └── G: 自己学習ループ（Phase 2のベストモデルベース）
```

### 期待される累積効果

| 提案 | PER改善幅 | Prosody改善幅 | 累積PER予測 | 累積Prosody F1予測 |
|------|----------|-------------|------------|-------------------|
| M4 + IPA正規化修正 | — | — | 3.43% | 0.784 |
| **+C+E = M7（Conformer + Focal Loss）** | **+0.02pp** | **+0.023** | **3.45%** | **0.807 ✅** |
| +B（疑似ラベル拡張） | -0.1 〜 -0.3pp | ±0 | ~3.1-3.3% | 0.807 |
| +D（Encoder事前学習） | -0.2 〜 -0.5pp | +0.005 | ~2.7-3.1% | 0.81-0.83 |
| +F（学習レシピ） | -0.1 〜 -0.2pp | ±0 | ~2.5-2.9% | 0.81-0.83 |
| +G（自己学習） | -0.2 〜 -0.5pp | +0.01 〜 +0.02 | ~2-2.5% | 0.82-0.85 |

**達成状況**: WikiPron PER 目標 < 8.9% **達成**（3.45%）、Prosody F1 目標 > 0.80 **達成**（0.807）。**全目標達成。**

**残りの主要エラー**: `e→i`（1,915件、長母音混同）と `o→u`（1,097件）は音声的類似性に起因する真のモデルエラー。将来的には長母音トークン `e:` / `o:` の導入で対応可能。

---

## 5. 各提案の変更対象ファイル一覧

| ファイル | A | B | C | D | E | F | G |
|---------|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `configs/vocab/ja_phones.txt` | x | | | | | | |
| `configs/vocab/ja_prosody_or_stress.txt` | x | | | | | | |
| `configs/train/ja_improved_v2_pseudo.yaml` | | x | x | x | x | x | |
| `scripts/train/g2p_utils.py` | | | x | | | | |
| `scripts/train/train_g2p.py` | | | x | | | | |
| `scripts/train/build_vocab.py` | x | | | | | | |
| `scripts/train/pretrain_encoder.py` | | | | x | | | |
| `scripts/data/extract_wiki_words.py` | | x | | | | | |
| `scripts/data/generate_pseudo_labels.py` | | x | | | | | |
| `scripts/data/generate_self_labels.py`（新規） | | | | | | | x |
| 学習データTSV前処理スクリプト（新規） | x | | | | | | |
| `data/pretrain/` | | | | x | | | |

### 検証方法

```bash
# WikiPron評価
python scripts/train/eval_g2p.py --config <config> --checkpoint <ckpt> --split wikipron --detailed

# ja_test評価
python scripts/train/eval_g2p.py --config <config> --checkpoint <ckpt> --split test --max-samples 1000

# 拗音エラー確認: confusion matrixの y→del 件数が減少しているか
# プロソディ記号別F1: $ のF1が0.692から改善しているか
```
