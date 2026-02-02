# 調査結果と要件まとめ（現時点）

作成日: 2026-01-30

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

## 6. 次の短期タスク
1) 日本語プロソディ記号セットの実装（ESPnet準拠）
2) 英語ARPAbet → IPA変換規則の確定
3) 評価データセット（既知語/OOV）の作成

---

このドキュメントは、調査結果と要件定義を「現時点の合意」として統合したサマリーです。
