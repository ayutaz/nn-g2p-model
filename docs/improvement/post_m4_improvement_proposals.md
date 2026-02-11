# M4以降の改善提案書

## 1. M4時点のエラー分析サマリ

### 1.1 現状の評価結果

| メトリクス | 目標 | M4実績 | 差分 |
|-----------|------|--------|------|
| WikiPron PER (IPA正規化あり) | < 8.9% | 9.96% | -1.06pp |
| ja_test PER | < 1% | 0.34% | **達成済** |
| Prosody F1 | > 0.80 | 0.784 | -0.016 |

### 1.2 WikiPron PER (9.96%) エラー内訳

総エラー: 20,001 / 190,969 ref phones（挿入 2,569, 削除 8,905, 置換 8,527）

| # | Confusion | 件数 | PER寄与 | 根本原因 |
|---|-----------|------|---------|----------|
| 1 | y → del | 8,386 | **4.39%** | 拗音子音の予測失敗（`ky`→`k`のみ出力し`y`欠落） |
| 2 | o → u | 2,155 | 1.13% | 母音 /o/ vs /u/ の混同 |
| 3 | e → i | 1,914 | 1.00% | 母音 /e/ vs /i/ の混同 |
| 4 | eps → u | 1,784 | 0.93% | 余分な /u/ 挿入（母音添加） |
| 5 | w → N | 1,299 | 0.68% | /w/ と撥音 /N/ の混同 |
| 6 | n → N | 1,037 | 0.54% | /n/ と撥音 /N/ の混同 |

**最大のボトルネック**: 拗音子音エラー（4.39%）だけで全PERの44%を占める。ボキャブラリに`ky`等の合成トークンが存在し、評価時のIPA正規化で`k`+`y`に分解されるため、モデルが`k`のみ出力して`y`が欠落する構造的問題。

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

### M5-A: 音素ボキャブラリ分解（拗音修正）

| 項目 | 内容 |
|------|------|
| **影響度** | 非常に高い |
| **工数** | 1-2日 |
| **リスク** | 低 |
| **期待PER改善** | -2.0 〜 -3.0pp (9.96% → ~7-8%) |
| **期待Prosody改善** | なし |

**課題**: 音素ボキャブラリに`ky`, `ry`, `gy`, `ny`, `hy`, `by`, `my`, `py`, `dy`, `fy`等の拗音合成トークンが含まれている。評価時のIPA正規化で`ky`→`[k, y]`に分解されるが、モデルは`ky`を単一トークンとして学習しているため、`k`のみを出力し`y`を欠落させるエラーが頻発。これが全PERの44%（4.39pp）を占める最大のエラー源。

**解決策**: 音素・プロソディボキャブラリから全ての合成拗音トークンを除去し、分解形に統一する。学習データの前処理で`ky`→`k y`（2トークン）に変換。

**変更対象ファイル**:
- `configs/vocab/ja_phones.txt` — `ky`, `ry`, `gy`, `ny`, `hy`, `by`, `my`, `py`, `dy`, `fy`, `ty`, `kw`, `gw`を削除
- `configs/vocab/ja_prosody_or_stress.txt` — 同上
- `scripts/train/build_vocab.py` — 分解データからボキャブラリ再構築
- 学習データTSVの前処理スクリプト（新規）— phones列を合成形→分解形に変換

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

### M5-C: プロソディ重み増加 + クラス別Focal Loss

| 項目 | 内容 |
|------|------|
| **影響度** | 高い |
| **工数** | 1-2日 |
| **リスク** | 低 |
| **期待PER改善** | なし |
| **期待Prosody改善** | +0.02 〜 +0.04 (0.784 → 0.80+) |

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

### M5-E: Conformer有効化

| 項目 | 内容 |
|------|------|
| **影響度** | 中 |
| **工数** | 低（config変更のみ） |
| **リスク** | 中 |
| **期待PER改善** | -0.2 〜 -0.5pp |
| **期待Prosody改善** | なし |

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
| M4（現状） | — | — | 9.96% | 0.784 |
| +A（ボキャブラリ分解） | -2.0 〜 -3.0pp | ±0 | ~7-8% | 0.784 |
| +B（疑似ラベル拡張） | -0.3 〜 -0.6pp | ±0 | ~6.5-7.5% | 0.784 |
| +C（プロソディ重み） | ±0 | +0.02 〜 +0.04 | ~6.5-7.5% | 0.80-0.82 |
| +D（Encoder事前学習） | -0.5 〜 -1.0pp | +0.005 | ~5.5-7% | 0.81-0.83 |
| +E（Conformer） | -0.2 〜 -0.5pp | ±0 | ~5-6.5% | 0.81-0.83 |
| +F（学習レシピ） | -0.2 〜 -0.4pp | ±0 | ~5-6% | 0.81-0.83 |
| +G（自己学習） | -0.5 〜 -1.0pp | +0.01 〜 +0.02 | ~4-5.5% | 0.82-0.85 |

**保守的な見積もり**: PER < 8.9%とProsody F1 > 0.80の両方が達成可能。

**M5-A（ボキャブラリ分解）単体でPER目標を達成する高い確率がある。** 4.39%の拗音エラークラスに直接対処するため、半分の改善でも9.96% - 2.2% = 7.76%で目標8.9%を下回る。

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
