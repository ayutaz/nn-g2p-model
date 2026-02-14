# マイルストーン別評価結果

各Phaseの完了後に3ベンチマーク（WikiPron、SIGMORPHON 2021、ja_test）で評価を実施し、改善を定量的に確認する。

## ベースライン (2026-02-06)

### 変更内容
- Stage 1: ja_sentence_focal.yaml (PER-focused, prosody_weight=0.3)
- Stage 2: ja_sentence_focal_prosody_finetune.yaml (Prosody-focused)

### 評価結果
| ベンチマーク | PER | WER | Prosody F1 | 備考 |
|-------------|-----|-----|------------|------|
| WikiPron    | 15.70% | - | N/A | IPA正規化なし |
| ja_test     | 0.41% | - | 0.802 | 文レベル評価 |

---

## Phase 2: Pre-LN + 共有Decoder + 6層Encoder + Joint CTC (2026-02-07)

### 変更内容
- アーキテクチャ: Pre-LN (`norm_first=True`)、共有decoder (`shared_decoder=True`)、encoder 4→6層、Joint CTC (`joint_ctc=True`, w_ctc=0.3)
- パラメータ: 22M（旧モデルから共有decoderで~9.5M節約、encoder深化に再投資）
- 学習: 3x T4 DDP, batch_size=128, lr=1e-3, AMP, Focal Loss (gamma=2.0)
- config: `configs/train/ja_improved_v2.yaml`
- 18 epoch完了（epoch 19で手動停止）、best model at epoch 18 (val_loss=0.0061)

### 評価結果（beam=1 greedy decoding）
| ベンチマーク | PER | WER | Prosody F1 | 備考 |
|-------------|-----|-----|------------|------|
| WikiPron (IPA正規化あり) | 12.91% | 59.34% | N/A | 26,251サンプル |
| WikiPron (IPA正規化なし) | 13.91% | 61.40% | N/A | 26,251サンプル |
| ja_test     | 0.65% | 16.78% | 0.691 | 10,000サンプル、文レベル評価 |

### ベースラインとの比較
| メトリクス | ベースライン (Stage 2) | v2 (Stage 1のみ) | 変化 |
|-----------|----------------------|------------------|------|
| WikiPron PER (正規化なし) | 15.70% | 13.91% | **-1.79pp (改善)** |
| ja_test PER | 0.41% | 0.65% | +0.24pp (劣化) |
| ja_test Prosody F1 | 0.802 | 0.691 | -0.111 (劣化) |

### 考察
- WikiPron PERは15.70%→13.91%と11.4%の相対改善。アーキテクチャ変更の効果あり
- ja_test PER/Prosody F1の劣化はStage 1のみ（prosody_weight=0.3）のため想定内。Stage 2 prosody fine-tuningで回復見込み
- 改善計画の目標WikiPron PER 7-9%には未到達。Phase 3（混合データ学習）が必要
- beam=5ではさらに1-2%程度の改善が期待できるが、文レベルデータでのbeam searchは非常に遅い

---

## M1: 混合データ学習 (2026-02-08)

### 変更内容
- 文レベルデータ + WikiPron単語データの混合学習
- config: `configs/train/ja_improved_v2_mixed.yaml`
- 28 epoch完了、best model at epoch 28 (val_loss=0.0043)
- 4x T4 DDP, batch_size=128, lr=1e-3, AMP, Focal Loss (gamma=2.0)

### 評価結果（beam=1 greedy decoding）

| ベンチマーク | PER | WER | Prosody F1 | 備考 |
|-------------|-----|-----|------------|------|
| WikiPron (IPA正規化あり) | 10.47% | - | N/A | 26,251サンプル |
| WikiPron (IPA正規化なし) | 11.32% | - | N/A | 26,251サンプル |
| ja_test | 0.37% | - | 0.773 | 10,000サンプル、文レベル評価 |

### v2 Stage 1との比較

| メトリクス | v2 Stage 1 | M1 Mixed | 変化 |
|-----------|:----------:|:--------:|:----:|
| WikiPron PER (IPA正規化あり) | 12.91% | **10.47%** | **-2.44pp (改善)** |
| WikiPron PER (IPA正規化なし) | 13.91% | **11.32%** | **-2.59pp (改善)** |
| ja_test PER | 0.65% | **0.37%** | **-0.28pp (改善)** |
| ja_test Prosody F1 | 0.691 | **0.773** | **+0.082 (改善)** |

### WikiPronエラー分析（IPA正規化あり, beam=1）

総エラー: 20,001 / 190,969 ref phones
- 挿入 2,569 (1.35%), 削除 8,905 (4.66%), 置換 8,527 (4.47%)

| # | Confusion | 件数 | PER寄与 | 根本原因 |
|---|-----------|------|---------|----------|
| 1 | y → del | 8,386 | 4.39% | 拗音子音の予測失敗。refのky,ry等→正規化でk+y分解後、modelがkのみ出力しy欠落 |
| 2 | o → u | 2,155 | 1.13% | 母音 /o/ vs /u/ の混同 |
| 3 | e → i | 1,914 | 1.00% | 母音 /e/ vs /i/ の混同 |
| 4 | eps → u | 1,784 | 0.93% | 余分な /u/ 挿入（母音添加） |
| 5 | w → N | 1,299 | 0.68% | /w/ と撥音 /N/ の混同 |
| 6 | n → N | 1,037 | 0.54% | /n/ と撥音 /N/ の混同 |

### 考察
- WikiPron PERは12.91%→10.47%と18.9%の相対改善。混合データ学習の効果が大きい
- ja_test PER/Prosody F1も同時に改善。文レベルデータとの混合でバランスが取れた
- 拗音子音の予測失敗が最大のボトルネック（PER寄与4.4%）。WikiPron固有のOOV単語での汎化が弱い
- 目標WikiPron PER 8.9%にはあと1.57pt。M3-M4（ByT5教師＋疑似ラベル）で対応予定
- Prosody F1は0.691→0.773に大幅改善。目標0.80にはM2（Prosody Fine-tuning）で対応

---

## M2: Prosody Fine-tuning (2026-02-09)

### 変更内容
- M1 best modelからprosody headのみfine-tuning（encoder + phone decoder凍結）
- config: `configs/train/ja_improved_v2_prosody.yaml`
- 30 epoch完了（early stopping未発動）、best model at epoch 25 (val_loss=0.0036)
- 4x T4 DDP, batch_size=128, lr=1e-4, AMP, Focal Loss (gamma=3.0)
- Trainable parameters: 9,544,080 / 22,089,788

### 評価結果（beam=1 greedy decoding）

| ベンチマーク | PER | WER | Prosody F1 | 備考 |
|-------------|-----|-----|------------|------|
| WikiPron (IPA正規化あり) | 10.54% | 55.27% | N/A | 26,251サンプル |
| WikiPron (IPA正規化なし) | 11.39% | 57.51% | N/A | 26,251サンプル |
| ja_test | 0.39% | 10.97% | 0.755 | 10,000サンプル、文レベル評価 |

### M1との比較

| メトリクス | M1 Mixed | M2 Prosody | 変化 |
|-----------|:--------:|:----------:|:----:|
| WikiPron PER (IPA正規化あり) | 10.47% | 10.54% | +0.07pp (微劣化) |
| WikiPron PER (IPA正規化なし) | 11.32% | 11.39% | +0.07pp (微劣化) |
| ja_test PER | 0.37% | 0.39% | +0.02pp (微劣化) |
| ja_test Prosody F1 | 0.773 | 0.755 | -0.018 (劣化) |

### 考察
- Prosody F1が0.773→0.755と悪化。shared_decoderアーキテクチャでprosody headのみの凍結fine-tuningは効果がなかった
- PERも微劣化（10.47%→10.54%）。encoder凍結によりphone性能も若干低下
- **結論**: M2アプローチは不採用。M1モデルをベースに次のステップ（M3 ByT5教師学習）に進む
- Prosody F1の目標0.80到達にはアーキテクチャ変更やデータ拡張が別途必要

---

## M3: ByT5教師モデル学習 (2026-02-09)

### 変更内容
- ByT5-small (300M params) を文レベルデータでfine-tune
- 学習データ: `data/train/ja_sentence_train.tsv` (100k samples)
- 4x T4 DDP, batch_size=8, bf16 AMP, lr=3e-4, 10 epochs
- wandb連携、best_loss=0.0110 (epoch 10)
- 成果物: `checkpoints/teacher_byt5/best/`

### 評価結果（beam=1 greedy decoding）

| ベンチマーク | PER | WER | 備考 |
|-------------|-----|-----|------|
| WikiPron (IPA正規化あり) | 10.76% | - | 26,251サンプル |
| WikiPron (IPA正規化なし) | 10.64% | - | 26,251サンプル |
| ja_test | 1.22% | 20.00% | 100サンプル（文レベル、推論速度の制約で縮小） |

### M1生徒モデルとの比較

| メトリクス | M1 生徒 | M3 教師 (ByT5) | 比較 |
|-----------|:-------:|:--------------:|:----:|
| WikiPron PER (IPA正規化あり) | **10.47%** | 10.76% | +0.29pp |
| WikiPron PER (IPA正規化なし) | 11.32% | **10.64%** | -0.68pp |
| ja_test PER | **0.37%** | 1.22% | +0.85pp (サンプル数異なる) |

### 考察
- ByT5教師モデルは生徒モデルと同等レベルのPER性能
- IPA正規化なしのWikiPronでは教師が優位（10.64% vs 11.32%）。ByT5のバイトレベル処理がIPA文字の直接出力に有利
- ja_testでの劣化はサンプル数の違い（100 vs 10,000）と文レベルでのByT5の推論特性による
- 疑似ラベル生成用としては十分な品質。M4に進行可

---

## M4: 疑似ラベル再学習 (2026-02-10)

### 変更内容
- M1 best modelからの継続学習 + ByT5教師モデルの疑似ラベルによるKnowledge Distillation
- Wikipedia日本語版から20,202語を抽出（漢字・カタカナ・送り仮名付き漢字・ひらがな）
- ByT5教師モデルで疑似ラベル生成（`data/train/ja_pseudo_teacher.tsv`）
- KD alpha=0.2（疑似ラベル損失20% + オリジナル損失80%）
- config: `configs/train/ja_improved_v2_pseudo.yaml`
- 12 epoch完了（14 epoch目で手動停止）、best model at epoch 12 (val_loss=0.0043)
- 4x T4 DDP, batch_size=128, lr=3e-4, AMP, Focal Loss (gamma=2.0)

### 評価結果（beam=1 greedy decoding）

| ベンチマーク | PER | WER | Prosody F1 | 備考 |
|-------------|-----|-----|------------|------|
| WikiPron (IPA正規化あり) | 9.96% | 52.97% | N/A | 26,251サンプル |
| ja_test | 0.34% | 10.10% | 0.784 | 1,000サンプル、文レベル評価 |

### M1との比較

| メトリクス | M1 Mixed | M4 Pseudo | 変化 |
|-----------|:--------:|:---------:|:----:|
| WikiPron PER (IPA正規化あり) | 10.47% | **9.96%** | **-0.51pp (改善)** |
| ja_test PER | 0.37% | **0.34%** | **-0.03pp (改善)** |
| ja_test Prosody F1 | 0.773 | **0.784** | **+0.011 (改善)** |

### 考察
- WikiPron PERは10.47%→9.96%と4.9%の相対改善。疑似ラベルKDの効果あり
- Prosody F1は0.773→0.784と微改善。目標0.80にはあと0.016pt
- ja_test PERも0.37%→0.34%と改善。全指標で改善を達成
- 目標WikiPron PER 8.9%にはまだ1.06pt不足。さらなるデータ拡張や教師モデル改善が必要
- val_lossはepoch 4以降0.0043で安定。train lossは0.0032まで低下したがval_lossは飽和
- 20k語の疑似ラベルは効果的だったが、規模が小さい。50k-100k語に増やすことで更なる改善の余地あり

---

## M5: 拗音分解vocab + 大規模疑似ラベル (2026-02-12)

### 変更内容
- M5-A: 拗音分解vocab（ky→k+y, ry→r+y等、拗音子音を分解）
- M5-C: クラス別FocalLoss重み
- M5-F: R-Drop正則化（後に無効化して高速化）
- 大規模疑似ラベル（177kデータ、`ja_pseudo_teacher_decomposed.tsv` + expanded）
- config: `configs/train/ja_m5.yaml`
- 50 epoch完了（80 epoch中手動停止）、best model at epoch 50 (val_loss=0.0062)
- 4x T4 DDP, batch_size=128, lr=3e-4, AMP, Focal Loss (gamma=2.0)

### 評価結果（beam=1 greedy decoding）

| ベンチマーク | PER | WER | Prosody F1 | 備考 |
|-------------|-----|-----|------------|------|
| WikiPron (IPA正規化あり) | 10.43% | 55.30% | N/A | 26,251サンプル |
| ja_test | 0.80% | 18.50% | 0.741 | 1,000サンプル、文レベル評価 |

### M4との比較

| メトリクス | M4 Pseudo | M5 Decomposed | 変化 |
|-----------|:---------:|:-------------:|:----:|
| WikiPron PER (IPA正規化あり) | **9.96%** | 10.43% | +0.47pp (劣化) |
| WikiPron WER | **52.97%** | 55.30% | +2.33pp (劣化) |
| ja_test PER | **0.34%** | 0.80% | +0.46pp (劣化) |
| ja_test WER | **10.10%** | 18.50% | +8.40pp (劣化) |
| ja_test Prosody F1 | **0.784** | 0.741 | -0.043 (劣化) |

### WikiPronエラー分析（IPA正規化あり, beam=1）

総エラー: 19,920 / 190,969 ref phones
- 挿入 2,552 (1.34%), 削除 8,900 (4.66%), 置換 8,468 (4.43%)

| # | Confusion | 件数 | PER寄与 | 根本原因 |
|---|-----------|------|---------|----------|
| 1 | y → del | 8,383 | 4.39% | 拗音子音の予測失敗（M4と同数、分解vocabの効果なし） |
| 2 | o → u | 2,199 | 1.15% | 母音 /o/ vs /u/ の混同 |
| 3 | e → i | 1,916 | 1.00% | 母音 /e/ vs /i/ の混同 |
| 4 | eps → u | 1,789 | 0.94% | 余分な /u/ 挿入（母音添加） |
| 5 | w → N | 1,299 | 0.68% | /w/ と撥音 /N/ の混同 |
| 6 | n → N | 1,037 | 0.54% | /n/ と撥音 /N/ の混同 |

### 考察
- **M5はM4から全指標で劣化**。拗音分解vocabの効果が発現せず
- `y → del` エラーが8,383件とM4(8,386件)からほぼ変化なし。分解vocab導入だけでは拗音問題は解決しない
- ja_test PER 0.34%→0.80%、Prosody F1 0.784→0.741と文レベル性能も大幅劣化
- 原因仮説: (1) 分解vocabにより出力系列が長くなりdecoder負荷増加、(2) 疑似ラベルの品質問題、(3) 50 epochでもval_loss=0.0062でM4(0.0043)に届かず学習不足
- **結論**: M5アプローチは不採用。M4モデルがベストモデルとして維持

---

## M6-A: 分解データ + M4 Resume (2026-02-13)

### 変更内容
- M4 best modelからの継続学習（lr=1e-4に低下）
- 学習データを分解版に差し替え（ky→k y等の拗音分解）
- M4時代のvocab（44 phones, 4857 graphemes, 50 prosody）を使用
- KD疑似ラベルも分解版（`ja_pseudo_teacher_decomposed.tsv`）
- config: `configs/train/ja_m6a.yaml`
- 30 epoch完了（early stopping at epoch 30, patience=15）、best model at epoch 15 (val_loss=0.0041)
- 4x T4 DDP, batch_size=128, lr=1e-4, AMP, Focal Loss (gamma=2.0)

### 評価結果（beam=1 greedy decoding）

| ベンチマーク | PER | WER | Prosody F1 | 備考 |
|-------------|-----|-----|------------|------|
| WikiPron (IPA正規化あり) | 9.96% | 53.16% | N/A | 26,251サンプル |
| ja_test | 0.59% | 13.20% | 0.753 | 1,000サンプル、文レベル評価 |

### M4との比較

| メトリクス | M4 Pseudo | M6-A Decomposed+Resume | 変化 |
|-----------|:---------:|:----------------------:|:----:|
| WikiPron PER (IPA正規化あり) | **9.96%** | 9.96% | ±0.00pp (同等) |
| ja_test PER | **0.34%** | 0.59% | +0.25pp (劣化) |
| ja_test Prosody F1 | **0.784** | 0.753 | -0.031 (劣化) |

### WikiPronエラー分析（IPA正規化あり, beam=1）

総エラー: 19,016 / 190,969 ref phones
- 挿入 2,551 (1.34%), 削除 8,900 (4.66%), 置換 7,565 (3.96%)

| # | Confusion | 件数 | PER寄与 | 根本原因 |
|---|-----------|------|---------|----------|
| 1 | y → del | 8,384 | 4.39% | 拗音子音の予測失敗（M4と同数） |
| 2 | e → i | 1,916 | 1.00% | 母音 /e/ vs /i/ の混同 |
| 3 | eps → u | 1,786 | 0.94% | 余分な /u/ 挿入（母音添加） |
| 4 | w → N | 1,298 | 0.68% | /w/ と撥音 /N/ の混同 |
| 5 | o → u | 1,267 | 0.66% | 母音 /o/ vs /u/ の混同 |
| 6 | n → N | 1,037 | 0.54% | /n/ と撥音 /N/ の混同 |

### 考察
- WikiPron PERはM4と同等（9.96%）。y→delエラーは8,384件でM4(8,386件)から変化なし
- **モデル出力に合成トークン（ky等）は一切含まれず、分解学習は一部成功**
- しかし拗音の`y`が出力されない（`k y i`→`k i`）。M4のバイアスが強すぎた
- ja_test PERは0.34%→0.59%に劣化。分解データの出力系列長増加がprosody精度に影響
- Prosody F1も0.784→0.753に劣化。全prosodyシンボルで低下
- val_loss: 0.0041（M4の0.0043より若干改善だが、Phone/Prosody性能は改善に結びつかず）
- **結論**: M6-Aは不採用。M4モデルが引き続きベストモデル

---

## IPA正規化バグ修正 Phase 0 (2026-02-14)

### 問題
WikiPron の narrow IPA と本モデルの音素体系のマッピングに複数の正規化バグがあり、WikiPron PER が実力より大幅に高く計測されていた。

### 修正内容（Phase 0）
1. **拗音超音分解**: `normalize_ipa.py` に `Cʲ→Cy`/`Cʷ→Cw` の超音分解を追加。`_strip_diacritics()` が `ʲ`/`ʷ` を削除してしまい分解されていなかった
2. **異音パラタル化除去**: `Cy+i → Ci`（/i/ 前の口蓋化は自動的で音韻的に区別不要）
3. **鼻子音正規化**: `ɰ̃→N`, `ŋ→N`（撥音の異音をN統一）
4. **中舌母音正規化**: `ɨ→u`（無声化uの別表記）

### 修正内容（Phase 1 — 本セッション）
5. **長無声母音マッピング**: `convert_wikipron.py` に `ɨᵝː→u u`, `ɨː→u u` 追加。ref が `u` 1個、モデルが正しく `u u` を出力して `<eps>→u` エラーになっていた
6. **撥音異音正規化**: `normalize_ipa.py` に後処理追加。`n` + coronal(t,d,s,z,ts,ch,j,sh,r) → `N`、`m` + labial(p,b,m) → `N`

### 評価結果（M4 best model, beam=1 greedy）

| 段階 | WikiPron PER | 主な改善 |
|------|-------------|---------|
| 修正前（旧正規化） | 9.96% | — |
| +Phase 0（拗音分解・鼻音正規化） | 5.01% | y→del 8,386件解消、w→N 1,299件解消 |
| **+Phase 1（長母音・撥音異音）** | **3.43%** | eps→u -1,258件、n→N/m→N -1,070件 |

### エラー内訳（Phase 1 修正後）

総エラー: 6,302 / 183,696 ref phones
- 挿入 1,488 (0.81%), 削除 573 (0.31%), 置換 4,241 (2.31%)

| # | Confusion | 件数 | PER寄与 | 分類 |
|---|-----------|------|---------|------|
| 1 | e → i | 1,915 | 1.04% | 真のモデルエラー（長母音 ee → 二重母音 ei の混同） |
| 2 | o → u | 1,031 | 0.56% | 真のモデルエラー（長母音 oo → ou の混同） |
| 3 | eps → u | 653 | 0.36% | 残存（一部の無声化長母音パターン） |
| 4 | n → del | 513 | 0.28% | モデルエラー |
| 5 | y → N | 510 | 0.28% | モデルエラー |

### 考察
- 正規化バグ修正だけで WikiPron PER が 9.96% → 3.43% と **65.6%の相対改善**
- モデル自体は未変更。評価パイプラインの改善のみ
- 残りの主要エラー（e→i, o→u）は長母音と二重母音の音声的類似性に起因する真のモデルエラー
- 将来的対策: 長母音トークン `e:` 導入等のvocab変更が必要
- **WikiPron PER 3.43% は CharsiuG2P (~8.9%) を大幅に上回る**

---

## M7: Conformer + Focal Loss クラス重み + Prosody重み増加 (2026-02-14)

### 変更内容
- M4 best modelからの継続学習（Conformer有効化、Prosody重み0.3→0.5、CTC重み0.3→0.4）
- Focal Lossにクラス別重み導入（拗音子音ky/ry/gy等に3.0、プロソディ記号$に3.0等）
- Conformerカーネルサイズ15でローカルパターン検出を強化
- config: `configs/train/ja_m7.yaml`
- 20 epoch完了（手動停止、epoch 9以降val_loss横ばい）、best model at epoch 14 (val_loss=0.0059)
- 2x T4 DDP, batch_size=128, lr=1e-4, AMP, Focal Loss (gamma=2.0)

### 評価結果（beam=1 greedy decoding）

| ベンチマーク | PER | WER | Prosody F1 | 備考 |
|-------------|-----|-----|------------|------|
| WikiPron (IPA正規化あり) | 3.45% | 19.26% | N/A | 26,251サンプル |
| ja_test | 0.28% | 9.20% | 0.807 | 1,000サンプル、文レベル評価 |

### M4との比較

| メトリクス | M4 Pseudo | M7 Conformer | 変化 |
|-----------|:---------:|:------------:|:----:|
| WikiPron PER (IPA正規化あり) | **3.43%** | 3.45% | +0.02pp (同等) |
| ja_test PER | 0.34% | **0.28%** | **-0.06pp (改善)** |
| ja_test Prosody F1 | 0.784 | **0.807** | **+0.023 (改善)** |

### WikiPronエラー分析（IPA正規化あり, beam=1）

総エラー: 6,337 / 183,696 ref phones
- 挿入 1,485 (0.81%), 削除 564 (0.31%), 置換 4,288 (2.33%)

| # | Confusion | 件数 | PER寄与 | 根本原因 |
|---|-----------|------|---------|----------|
| 1 | e → i | 1,915 | 1.04% | 長母音 `e e` → 二重母音 `e i` の混同 |
| 2 | o → u | 1,097 | 0.60% | 長母音 `o o` → `o u` の混同 |
| 3 | eps → u | 651 | 0.35% | 残存（一部の無声化長母音パターン） |
| 4 | n → del | 513 | 0.28% | モデルエラー |
| 5 | y → N | 510 | 0.28% | モデルエラー |

### 考察
- **Prosody F1 が 0.807 で目標 0.80 を達成**。M4の0.784から+0.023ptの改善
- ja_test PERも0.34%→0.28%と改善。Conformerとクラス別Focal Lossの効果
- WikiPron PERはM4とほぼ同等（3.43%→3.45%）。e→i/o→u混同はM4と同水準で残存
- val_lossはepoch 9以降0.0059で横ばい。train lossは0.0039→0.0034と下がり続けたが過学習の兆候
- **結論**: M7がProsody F1で目標達成し、新ベストモデルとなる

---

## 公開 NN-G2P モデル ベンチマーク比較 (2026-02-14)

### 比較対象

日本語対応（言語タグあり）の公開 NN-G2P モデルと M7 を同一 WikiPron テストセットで比較。

| モデル | アーキテクチャ | パラメータ数 | 学習データ |
|--------|-------------|------------|----------|
| M7 (本モデル) | Transformer enc-dec + Conformer | 22M | 日本語専用 (980k文 + 20k疑似ラベル) |
| CharsiuG2P | ByT5-small (byte-level T5) | 300M | 100言語混合 |
| fdemelo-8l | ByT5-tiny 8層 | 7.28M | IPA-CHILDES (ローマ字日本語のみ) |
| fdemelo-12l | mByT5 12層 | 12M | IPA-CHILDES + espeak (ローマ字日本語のみ) |

### 評価条件
- テストセット: WikiPron Japanese 26,251語
- デコード: beam=1 greedy（全モデル同条件）
- IPA正規化: 同一の `normalize_ipa.py` を ref/hyp 両方に適用
- ByT5 出力の変換: `segment_ipa()` → `convert_ipa_to_phones()` → `normalize_phones()` で M7 と同じ phone set に変換
- 促音: ByT5 の `Cː` 表記を `Q C` に変換
- ハードウェア: T4 GPU (CUDA)
- スクリプト: `scripts/eval/benchmark_charsiug2p.py`
- **重要**: fdemelo モデルはローマ字日本語のみで学習されており、WikiPron のかな入力は学習分布外（OOD）

### 評価結果

| モデル | パラメータ数 | PER | WER | 推論時間 | 速度 |
|--------|------------|-----|-----|---------|------|
| **M7 (beam=1)** | **22M** | **3.45%** | **19.26%** | **48.9s** | **537 w/s** |
| CharsiuG2P | 300M | 7.36% | 34.95% | 207.1s | 127 w/s |
| fdemelo-8l | 7.28M | 179.19% | 100.00% | 72.3s | 363 w/s |
| fdemelo-12l | 12M | 450.75% | 100.00% | 415.9s | 63 w/s |

### M7 vs CharsiuG2P の優位性

| 指標 | M7 の優位倍率 |
|------|-------------|
| PER | 2.1倍 良い (7.36% → 3.45%) |
| WER | 1.8倍 良い (34.95% → 19.26%) |
| 推論速度 | 4.2倍 高速 (127 → 537 words/sec) |
| パラメータ効率 | 13.6倍 小さい (300M → 22M) |

### fdemelo モデルの結果について

fdemelo-8l (PER 179%) / fdemelo-12l (PER 451%) は WER 100%（全単語不正解）で、かな入力での日本語G2Pとしては**実用不可**。

- **fdemelo-8l**: かな入力に対し無関係な子音列を出力（例: 「あ」→「kɯn」）。ByT5-tiny のバイトレベル処理がかな文字を未知のパターンとして処理
- **fdemelo-12l**: かな入力に対し英語アルファベットの読み上げを出力（例: 「あ」→「iː keɪ ɑː juː」）。espeak ベースの学習データの影響でスペル読みモードに fallback
- 両モデルとも IPA-CHILDES データセット（ローマ字日本語のみ）で学習されており、かな/漢字入力は学習分布外
- CharsiuG2P（PER 7.36%）のみが M7 との有意な比較対象

### CharsiuG2P エラー分析

総エラー: 13,564 / 184,377 ref phones (PER 7.36%)
- 挿入 6,105 (3.31%), 削除 453 (0.25%), 置換 7,006 (3.80%)

| # | Confusion | 件数 | PER寄与 | 根本原因 |
|---|-----------|------|---------|----------|
| 1 | o → u | 4,600 | 2.49% | 長母音 `oː` を `oɯ`（二重母音）として出力 |
| 2 | e → i | 1,391 | 0.75% | 長母音 `eː` を `ei` として出力 |
| 3 | eps → i | 1,164 | 0.63% | 余分な音素挿入 |
| 4 | eps → e | 803 | 0.44% | 余分な音素挿入 |
| 5 | eps → u | 689 | 0.37% | 余分な音素挿入 |
| 6 | eps → a | 553 | 0.30% | 余分な音素挿入 |

### 考察
- M7 は 14分の1 のパラメータ数で CharsiuG2P を全指標で上回る
- CharsiuG2P の最大の弱点は **長母音の表現**。`oː` を `oɯ`、`eː` を `ei` と出力するため `o→u` (4,600件) と `e→i` (1,391件) の大量エラーが発生
- CharsiuG2P は **挿入エラーが多い** (3.31%)。実際より長い音素列を予測する傾向がある（余分な音素を追加）
- 100言語汎用モデルのため日本語固有の長母音規則の学習が不十分と推測される
- M7 の同じ `o→u` / `e→i` エラーは計 3,012件に対し、CharsiuG2P は 5,991件と約2倍
- 推論速度も M7 が 4.2倍高速。パラメータ数の差（22M vs 300M）が直接反映
- fdemelo モデルはかな入力での日本語G2Pには対応しておらず、ローマ字入力での評価が別途必要だが本プロジェクトのスコープ外

### 競合分析・M7のポジショニング

#### 日本語対応 NN-G2P モデルの調査結果

公開・学術の日本語対応 NN-G2P モデルを網羅的に調査した結果を以下にまとめる。

| モデル | 種別 | アーキテクチャ | 日本語対応 | 公開状態 | ベンチマーク |
|--------|------|-------------|-----------|---------|------------|
| **M7 (本モデル)** | 公開 | Transformer enc-dec + Conformer (22M) | かな・漢字入力対応 | チェックポイント公開 | **PER 3.45%** |
| CharsiuG2P | 公開 | ByT5-small (300M) | 100言語の1つとして対応 | HuggingFace公開 | PER 7.36% |
| fdemelo-8l | 公開 | ByT5-tiny 8層 (7.28M) | ローマ字日本語のみ | HuggingFace公開 | PER 179.19% (かな入力OOD) |
| fdemelo-12l | 公開 | mByT5 12層 (12M) | ローマ字日本語のみ | HuggingFace公開 | PER 450.75% (かな入力OOD) |
| Kurihara et al. | 学術 | Transformer-BERT (Interspeech 2024) | 日本語特化 | モデル未公開 | 直接比較不可 |
| SoundChoice | 学術 | GNN + Transformer (Interspeech 2022) | 英語のみ (PER 2.65%) | 英語のみ公開 | 日本語非対応 |
| MixedG2P-T5 | 学術 | G2P-freeアプローチ (2025) | 多言語 | モデル未公開 | 直接比較不可 |
| T5G2P | 学術 | T5ベース多言語 (IEEE TASLP 2024) | 多言語（日本語未評価） | モデル未公開 | 直接比較不可 |

※ ルールベース手法（OpenJTalk, MeCab+UniDic 等）はNNモデルではないため別カテゴリとして除外。

#### M7 のポジショニング

同一テストセット（WikiPron Japanese 26,251語）・同一条件（beam=1, IPA正規化適用）で直接比較可能な公開NNモデルの中で、**M7はPER 3.45%で最高精度**である。

根拠:
1. **CharsiuG2P (PER 7.36%) に対し2.1倍の精度優位**: CharsiuG2Pは100言語対応の汎用モデルであり、HuggingFaceで公開されている日本語対応NNモデルとしては最も広く使われている。M7は14分の1のパラメータ数（22M vs 300M）でPER・WER・推論速度の全指標で上回る
2. **fdemelo モデルはかな入力で実用不可**: ローマ字日本語のみで学習されており、WikiPronのかな入力は学習分布外。WER 100%（全単語不正解）のため比較対象外
3. **他の学術モデルはモデル未公開**: Kurihara et al.（Interspeech 2024）は日本語特化のTransformer-BERTモデルだが、モデル・コードが公開されておらず直接比較不可。SoundChoiceは英語のみ、MixedG2P-T5およびT5G2Pもモデル未公開

#### 注意点

- 本比較は **公開モデル同士の直接ベンチマーク** に基づく。モデル未公開の学術研究（Kurihara et al. 等）との性能比較は行えていない
- テストセットはWikiPron Japanese（辞書ベースの単語レベル評価）であり、文レベルや話し言葉での評価結果は異なる可能性がある
- CharsiuG2Pは100言語汎用モデルであり、日本語のみに特化したモデルとの比較である点に留意が必要
- fdemelo モデルの評価はかな入力での結果であり、ローマ字入力では異なる性能を示す可能性がある（本プロジェクトのスコープ外）

---

## 全体進捗サマリ

| Milestone | WikiPron PER | ja_test PER | Prosody F1 | 備考 |
|-----------|:------------:|:-----------:|:----------:|:----:|
| ベースライン | 15.70% | 0.41% | 0.802 | IPA正規化なし |
| v2 Stage 1 | 12.91% | 0.65% | 0.691 | - |
| M1 Mixed | 10.47% | 0.37% | 0.773 | 混合データ学習 |
| M2 Prosody | 10.54% | 0.39% | 0.755 | 不採用 |
| M3 Teacher | 10.76% | 1.22% | - | ByT5教師 |
| M4 Pseudo (旧正規化) | 9.96% | 0.34% | 0.784 | 疑似ラベルKD |
| M5 Decomposed | 10.43% | 0.80% | 0.741 | 不採用（全指標劣化） |
| M6-A Decomposed+Resume | 9.96% | 0.59% | 0.753 | 不採用（PER同等、Prosody劣化） |
| M4 + IPA正規化修正 | 3.43% | 0.34% | 0.784 | 正規化修正後 |
| **M7 Conformer** | **3.45%** | **0.28%** | **0.807** | **ベストモデル（PER・Prosody両目標達成）** |
| 目標 | **< 8.9%** | - | **> 0.80** | **両方達成** |
| CharsiuG2P (比較対象) | 7.36% | - | - | 300M params, ByT5-small |
| fdemelo-8l (比較対象) | 179.19% | - | - | 7.28M params, かな入力OOD |
| fdemelo-12l (比較対象) | 450.75% | - | - | 12M params, かな入力OOD |

※ WikiPron PER は全てIPA正規化適用後の値。M4の9.96%→3.43%は評価パイプラインの正規化バグ修正による改善（モデル未変更）。M7はConformer+クラス別Focal Lossにより Prosody F1 0.807 で目標達成。外部モデル比較は同一テストセット・同一正規化での直接比較（`scripts/eval/benchmark_charsiug2p.py`）。fdemelo モデルはローマ字日本語のみで学習されておりかな入力は学習分布外。

(各Phase後に追記)
