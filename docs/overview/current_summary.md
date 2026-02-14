# 調査結果と要件まとめ（現時点）

作成日: 2026-01-30
更新日: 2026-02-14

## 1. 目的
- 日本語・英語対応のG2Pモデルを**精度優先**で構築する。
- 日本語は**アクセント付き評価**を行う。
- 早期に実用化できる最小構成を作り、将来的に統合モデル化する。

## 2. 既存調査の要点
- **英語**: 辞書＋ニューラル補完が主流。ARPAbet＋ストレスが標準的。
- **日本語**: 形態素解析＋辞書中心。アクセント情報を含む評価が重要。
- **多言語**: 1モデル統合は可能だが、精度優先なら言語別で詰めてから統合が安全。

参照:
- 既存モデル調査: `docs/research/existing_models.md`
- 精度優先の短縮リストと評価計画: `docs/research/shortlist_and_eval.md`
- 全体調査まとめ: `docs/research/g2p_research.md`
- 次の具体タスク: `docs/plans/next_steps.md`
- 評価データ計画: `docs/eval/eval_dataset_plan.md`
- 評価スクリプト仕様: `docs/eval/eval_scripts.md`
- ベースライン結果: `docs/eval/baseline_results.md`
- ニューラルベースライン結果: `docs/eval/neural_baseline_results.md`
- 学習パイプライン設計: `docs/plans/training_pipeline.md`
- マイルストーン別評価結果: `docs/eval/milestone_results.md`
- M4以降の改善提案: `docs/improvement/post_m4_improvement_proposals.md`

## 3. 出力仕様（確定）
- **内部標準**: IPA音素列 + プロソディ記号
- **英語**: ARPAbet＋ストレスを受け、内部でIPAへ変換
- **日本語**: pyopenjtalk の g2p / full-context を基準とし、
  **アクセント評価は ESPnet 準拠（pyopenjtalk_prosody）**で行う

詳細: `docs/specs/requirements.md`

## 4. 評価方針（確定）
- **基本指標**: PER（Phoneme Error Rate）
- **英語ストレス**: ストレス一致率（0/1/2）
- **日本語アクセント**: プロソディ記号のF1（境界/上昇/下降）
- **データ分割**: 既知語 vs OOV を分離評価
- **初期評価規模**: 各言語 既知語 5,000 / OOV 1,000

詳細: `docs/specs/requirements.md`

## 5. 開発方針（確定）
- **機械学習ベースで精度を向上**させる。
- **Phase 1**: 日本語・英語を言語別モデルで最速に精度確保。
- **Phase 2**: 共通表記（IPA+プロソディ）を基準に統合モデル化。

## 6. 学習データ
- **英語**: `data/train/en_train.tsv` 224,442行（CMUdict + MFA、eval除外）
- **日本語（単語）**: `data/train/ja_train_300k.tsv` 300k行（wordfreq + Sudachi）
- **日本語（文レベル）**: `data/train/ja_sentence_train.tsv`（Wikipedia日本語版から生成）
- **疑似ラベル**: `data/train/ja_pseudo_teacher.tsv` 20,202語（ByT5教師モデル生成）
- **vocab**: `configs/vocab/*` 生成済み

## 7. 学習パイプライン
- **config**: `configs/train/ja_improved_v2_pseudo.yaml`（M4ベストモデル）
- **train**: `scripts/train/train_g2p.py`（wandbログ対応、DDP対応）
- **eval**: `scripts/train/eval_g2p.py`（PER/Stress/Prosody）
- **疑似ラベル生成**: `scripts/data/generate_pseudo_labels_fast.py`
- **文レベルデータ生成**: `scripts/train/build_sentence_dataset_ja.py`

## 8. 学習手法
- **文+単語混合学習**: 文レベル70% + 単語レベル30%の混合でドメインミスマッチ解消（M1）
- **Knowledge Distillation**: ByT5-small教師モデルの疑似ラベルによるKD（alpha=0.2）（M4）
- **アーキテクチャ**: Pre-LN + 共有Decoder + 6層Encoder + Joint CTC（22Mパラメータ）
- **Focal Loss**: gamma=2.0、クラス不均衡対応

## 9. 次の短期タスク
1) Prosody F1 0.80 到達（現状0.784、あと0.016pt）
2) `e→i` / `o→u` 長母音混同エラー対策（残り主要エラー、合計 ~2,950件）
3) 長母音トークン `e:` 導入の検討（vocab変更が必要）

詳細: `docs/plans/next_steps.md`

## 10. 最新ベストモデル結果（M4 + IPA正規化修正, 2026-02-14）

| ベンチマーク | PER | Prosody F1 | 備考 |
|-------------|-----|------------|------|
| WikiPron (IPA正規化あり) | **3.43%** | N/A | 26,251サンプル |
| ja_test | **0.34%** | **0.784** | 1,000サンプル、文レベル評価 |

※ WikiPron PER は IPA正規化バグ修正（拗音分解・撥音異音・長無声母音）により 9.96% → 3.43% に改善。モデル自体は M4 のまま。

## 11. マイルストーン進捗サマリ

| Milestone | WikiPron PER | ja_test PER | Prosody F1 | 状態 |
|-----------|:------------:|:-----------:|:----------:|:-----|
| ベースライン | 15.70% | 0.41% | 0.802 | 完了 |
| v2 Stage 1 | 12.91% | 0.65% | 0.691 | 完了 |
| M1 Mixed | 10.47% | 0.37% | 0.773 | 完了 |
| M2 Prosody | 10.54% | 0.39% | 0.755 | 不採用 |
| M3 Teacher | 10.76% | 1.22% | - | 完了（教師モデル） |
| M4 Pseudo (旧正規化) | 9.96% | 0.34% | 0.784 | 完了 |
| M5 Decomposed | 10.43% | 0.80% | 0.741 | 不採用（全指標劣化） |
| M6-A Resume | 9.96% | 0.59% | 0.753 | 不採用（Prosody劣化） |
| **M4 + IPA正規化修正** | **3.43%** | **0.34%** | **0.784** | **ベストモデル** |

※ WikiPron PER目標 < 8.9% は達成済み。Prosody F1目標 > 0.80 は未達（0.784）。

詳細: `docs/eval/milestone_results.md`

---

このドキュメントは、調査結果と要件定義を「現時点の合意」として統合したサマリーです。
