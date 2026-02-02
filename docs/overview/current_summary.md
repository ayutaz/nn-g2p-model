# 調査結果と要件まとめ（現時点）

作成日: 2026-01-30
更新日: 2026-02-02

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

## 6. 学習データ生成（完了）
- **英語**: `data/train/en_train.tsv` 224,442行（CMUdict + MFA、eval除外）
- **日本語**: `data/train/ja_train.tsv` 20,000行（wordfreq + Sudachi、eval除外、`run_marine=True`）
- **vocab**: `configs/vocab/*` 生成済み
- **注記**: 日本語は速度優先で 20k に制限。必要なら拡大可能。

## 7. 学習パイプライン（実装済み）
- **config**: `configs/train/en_small.yaml` / `configs/train/ja_small.yaml`
- **train**: `scripts/train/train_g2p.py`（wandbログ対応）
- **eval**: `scripts/train/eval_g2p.py`（PER/Stress/Prosody）

## 8. 初期学習結果（sanity check）
- **英語**: PER 0.3687 / Stress Acc 0.6812（dev 500件, 5k/2epoch）
- **日本語**: PER 1.1086 / Prosody F1 0.4478（dev 500件, 5k/2epoch）
詳細: `docs/eval/nn_train_results.md`

## 9. 次の短期タスク
1) 学習環境を **T4 GPU** に切り替えて本格学習
2) 学習データ拡張 + epoch増加で精度改善
3) 評価結果の継続記録（`docs/eval/` へ追記）

## 10. 最新ベースライン結果（2026-02-02）
- **英語 g2p_en**: PER 0.0349 / Stress Acc 0.9486
- **英語 OpenPhonemizer**: PER 0.3058 / Stress Acc 0.6012
- **日本語 marine**: Prosody F1 0.9575（失敗 0）

---

このドキュメントは、調査結果と要件定義を「現時点の合意」として統合したサマリーです。
