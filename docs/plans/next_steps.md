# 次の具体タスク（短期・実行計画）

作成日: 2026-01-30
更新日: 2026-02-14

## 完了済み
- 日本語プロソディ記号仕様確定（ESPnet準拠）
- ARPAbet→IPA変換表確定＋カバレッジ検証
- 評価データ生成（英/日）
- ベースライン評価（辞書/ニューラル）
- 学習データ生成スクリプト作成（英/日）
- vocab生成スクリプト作成
- 学習データ生成の実行（英/日）
- vocab生成の実行
- 学習用config（YAML）整備
- 学習/評価スクリプトの実装（wandb対応）
- 小規模学習の動作確認（英/日）
- ベースライン: Focal Loss 2-stage学習（WikiPron PER 15.70%）
- v2: Pre-LN + 共有Decoder + 6層Encoder + Joint CTC（WikiPron PER 12.91%）
- M1: 文+単語混合データ学習（WikiPron PER 10.47%）
- M2: Prosody Fine-tuning → **不採用**（Prosody F1劣化）
- M3: ByT5教師モデル学習（WikiPron PER 10.76%）
- M4: 疑似ラベルKnowledge Distillation → **ベストモデル**（WikiPron PER 9.96%、Prosody F1 0.784）
- M5: 拗音分解vocab + 大規模疑似ラベル → **不採用**（全指標劣化）
- M6-A: 分解データ + M4 Resume → **不採用**（PER同等、Prosody劣化）
- IPA正規化バグ修正 Phase 0: 拗音超音分解（Cʲ→Cy）、異音パラタル化除去（Cy+i→Ci）、鼻音正規化（ɰ̃→N, ŋ→N）、中舌母音（ɨ→u）→ WikiPron PER 9.96%→5.01%
- IPA正規化バグ修正 Phase 1: 長無声母音（ɨᵝː→u u）、撥音異音（n+coronal→N, m+labial→N）→ WikiPron PER 5.01%→**3.43%**
- **WikiPron PER目標 < 8.9% 達成**（3.43%、CharsiuG2P ~8.9% を大幅上回る）

## 次の短期タスク
1) Prosody F1 0.80 到達（現状0.784、あと0.016pt）
2) `e→i` 長母音混同（1,915件）: `e e` → `e i` の二重母音混同対策
3) `o→u` 長母音混同（1,031件）: `o o` → `o u` の二重母音混同対策
4) 長母音トークン `e:` / `o:` 導入の検討（vocab変更が必要）
5) 疑似ラベルデータの拡張（現20k→50-100k語）による追加改善

## 参考
- 学習設計: `docs/plans/training_pipeline.md`
- 評価結果: `docs/eval/baseline_results.md`
- ニューラル評価結果: `docs/eval/neural_baseline_results.md`
- マイルストーン別評価結果: `docs/eval/milestone_results.md`
- M4以降の改善提案: `docs/improvement/post_m4_improvement_proposals.md`
