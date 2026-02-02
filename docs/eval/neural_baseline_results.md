# ニューラルG2P ベースライン評価

作成日: 2026-02-02

## 対象
- 英語: g2p_en / OpenPhonemizer（利用可能なら）
- 日本語: pyopenjtalk + marine（利用可能なら）

## 英語（EN）
- 評価件数: 4800
- g2p_en PER: 0.034903
- g2p_en Stress Error Rate: 0.051383
- g2p_en Stress Accuracy: 0.948617
- g2p_en 失敗件数: 0
- OpenPhonemizer PER: 0.305752
- OpenPhonemizer Stress Error Rate: 0.398826
- OpenPhonemizer Stress Accuracy: 0.601174
- OpenPhonemizer 失敗件数: 0
- 注: IPAトークナイズはARPAbet由来の記号セットで近似

## 日本語（JA）
- 評価件数: 4800
- marine PER: 0.000000
- marine Prosody F1: 0.957455 (P=0.966877, R=0.948215)
- marine 失敗件数: 0
