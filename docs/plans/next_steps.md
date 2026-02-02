# 次の具体タスク（短期・実行計画）

作成日: 2026-01-30
更新日: 2026-02-02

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

## 次の短期タスク
1) 学習環境を **T4 GPU** に切り替えて本格学習
2) 学習後の評価値を継続的に `docs/eval/` に反映
3) 学習データ拡張とepoch増加で精度改善

## 参考
- 学習設計: `docs/plans/training_pipeline.md`
- 評価結果: `docs/eval/baseline_results.md`
- ニューラル評価結果: `docs/eval/neural_baseline_results.md`
