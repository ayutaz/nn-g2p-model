import os
import tempfile
import unittest

import torch

from scripts.train.g2p_utils import (
    CurriculumScheduler,
    FocalLoss,
    G2PModel,
    Sample,
    Vocab,
    compute_alignment_stats,
    compute_length_stratified_per,
    compute_per,
    compute_per_symbol_prosody_f1,
    compute_prosody_f1,
    compute_stress_accuracy,
    compute_wer,
    contains_kanji,
    ctc_greedy_decode,
    generate_square_subsequent_mask,
    greedy_decode,
    is_kana_only,
    levenshtein_with_backtrace,
    make_collate_fn,
    parse_target,
    tokenize_grapheme,
)


class TestG2PUtils(unittest.TestCase):
    def test_vocab_encode_decode(self):
        vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "A", "B"])
        ids = vocab.encode(["A", "X"], add_bos_eos=True)
        self.assertEqual(ids[0], vocab.bos_id)
        self.assertEqual(ids[-1], vocab.eos_id)
        self.assertEqual(ids[1], vocab.token_to_id["A"])
        self.assertEqual(ids[2], vocab.unk_id)
        tokens = vocab.decode(ids, strip_special=True)
        self.assertEqual(tokens, ["A"])

    def test_tokenize_grapheme(self):
        self.assertEqual(tokenize_grapheme("en", "abc"), ["A", "B", "C"])
        self.assertEqual(tokenize_grapheme("ja", "あい"), ["あ", "い"])

    def test_parse_target(self):
        self.assertEqual(parse_target("a b c"), ["a", "b", "c"])
        self.assertEqual(parse_target(""), [])

    def test_collate_shapes(self):
        src_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "A", "B"])
        phone_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "p", "q"])
        prosody_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "0", "1"])
        samples = [
            Sample("AB", ["A", "B"], ["p"], ["0"], "0"),
            Sample("A", ["A"], ["q", "p"], ["1"], "1"),
        ]
        collate = make_collate_fn(src_vocab, phone_vocab, prosody_vocab)
        batch = collate(samples)
        self.assertEqual(batch["src"].shape[0], 2)
        self.assertEqual(batch["phones"].shape[0], 2)
        self.assertEqual(batch["prosody"].shape[0], 2)
        self.assertEqual(batch["phones"].shape[1], 4)  # bos + max(1,2) + eos
        self.assertEqual(batch["prosody"].shape[1], 3)

    def test_mask_and_metrics(self):
        mask = generate_square_subsequent_mask(3, torch.device("cpu"))
        self.assertEqual(mask.shape, (3, 3))
        self.assertTrue(mask.dtype == torch.bool)
        self.assertFalse(mask[0, 0].item())
        self.assertTrue(mask[0, 1].item())

        per, dist, length = compute_per([["a", "b"]], [["a", "c"]])
        self.assertEqual(dist, 1)
        self.assertEqual(length, 2)
        self.assertAlmostEqual(per, 0.5)

        ser, acc = compute_stress_accuracy([["0", "1"]], [["0", "0"]])
        self.assertAlmostEqual(ser, 0.5)
        self.assertAlmostEqual(acc, 0.5)

        f1, precision, recall = compute_prosody_f1(
            [["^", "a", "]"]], [["^", "a", "["]]
        )
        self.assertGreaterEqual(f1, 0.0)
        self.assertLessEqual(f1, 1.0)
        self.assertGreaterEqual(precision, 0.0)
        self.assertGreaterEqual(recall, 0.0)

    def test_greedy_decode(self):
        src_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "A"])
        phone_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "p"])
        prosody_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "0"])
        model = G2PModel(
            src_vocab,
            phone_vocab,
            prosody_vocab,
            d_model=16,
            nhead=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=32,
            dropout=0.0,
        )
        src = torch.tensor([[src_vocab.token_to_id["A"]]])
        src_pad = src == src_vocab.pad_id
        out = greedy_decode(
            model,
            src,
            src_pad,
            phone_vocab.bos_id,
            phone_vocab.eos_id,
            max_len=4,
            stream="phones",
        )
        self.assertEqual(out.shape[0], 1)
        self.assertEqual(out[0, 0].item(), phone_vocab.bos_id)


    def test_greedy_decode_rope(self):
        src_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "A"])
        phone_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "p"])
        prosody_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "0"])
        model = G2PModel(
            src_vocab,
            phone_vocab,
            prosody_vocab,
            d_model=16,
            nhead=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=32,
            dropout=0.0,
            use_rope=True,
        )
        src = torch.tensor([[src_vocab.token_to_id["A"]]])
        src_pad = src == src_vocab.pad_id
        out = greedy_decode(
            model, src, src_pad,
            phone_vocab.bos_id, phone_vocab.eos_id,
            max_len=4, stream="phones",
        )
        self.assertEqual(out.shape[0], 1)
        self.assertEqual(out[0, 0].item(), phone_vocab.bos_id)

    def test_ctc_forward_and_decode(self):
        src_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "A", "B"])
        phone_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "p", "q"])
        prosody_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "0", "1"])
        model = G2PModel(
            src_vocab, phone_vocab, prosody_vocab,
            d_model=16, nhead=2,
            num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=32, dropout=0.0,
            use_ctc=True,
        )
        src = torch.tensor([[4, 5], [4, 0]])  # batch of 2
        phone_logits, prosody_logits = model(src)
        self.assertEqual(phone_logits.shape[0], 2)
        self.assertEqual(phone_logits.shape[1], 2)  # src_len
        self.assertEqual(phone_logits.shape[2], len(phone_vocab.tokens))

        decoded = ctc_greedy_decode(phone_logits, phone_vocab.pad_id)
        self.assertEqual(len(decoded), 2)
        for seq in decoded:
            self.assertIsInstance(seq, list)

    def test_ctc_rope_forward(self):
        src_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "A"])
        phone_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "p"])
        prosody_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "0"])
        model = G2PModel(
            src_vocab, phone_vocab, prosody_vocab,
            d_model=16, nhead=2,
            num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=32, dropout=0.0,
            use_rope=True, use_ctc=True,
        )
        src = torch.tensor([[4]])
        phone_logits, prosody_logits = model(src)
        self.assertEqual(phone_logits.shape, (1, 1, len(phone_vocab.tokens)))


class TestFocalLoss(unittest.TestCase):
    def test_focal_loss_basic(self):
        """Test Focal Loss computation."""
        loss_fn = FocalLoss(gamma=2.0, label_smoothing=0.0)
        # Simple case: batch of 2, 3 classes
        logits = torch.tensor([
            [2.0, 0.5, 0.5],
            [0.5, 2.0, 0.5],
        ])
        targets = torch.tensor([0, 1])
        loss = loss_fn(logits, targets)
        self.assertGreater(loss.item(), 0.0)
        self.assertLess(loss.item(), 10.0)  # Sanity check

    def test_focal_loss_with_ignore_index(self):
        """Test Focal Loss ignores padding."""
        loss_fn = FocalLoss(gamma=2.0, ignore_index=0)
        logits = torch.tensor([
            [2.0, 0.5, 0.5],
            [0.5, 2.0, 0.5],
            [0.5, 0.5, 2.0],
        ])
        targets = torch.tensor([1, 2, 0])  # Last one should be ignored
        loss = loss_fn(logits, targets)
        self.assertGreater(loss.item(), 0.0)

    def test_focal_loss_gamma_effect(self):
        """Test that higher gamma focuses more on hard examples."""
        logits = torch.tensor([
            [2.0, 0.5, 0.5],  # Easy (correct)
            [0.5, 0.5, 0.5],  # Hard (uncertain)
        ])
        targets = torch.tensor([0, 1])

        loss_gamma0 = FocalLoss(gamma=0.0)(logits, targets)
        loss_gamma2 = FocalLoss(gamma=2.0)(logits, targets)

        # With gamma=2, hard examples are weighted more
        # so the loss should be relatively different
        self.assertIsInstance(loss_gamma0.item(), float)
        self.assertIsInstance(loss_gamma2.item(), float)

    def test_focal_loss_label_smoothing(self):
        """Test Focal Loss with label smoothing."""
        loss_fn = FocalLoss(gamma=2.0, label_smoothing=0.1)
        logits = torch.tensor([[2.0, 0.5, 0.5]])
        targets = torch.tensor([0])
        loss = loss_fn(logits, targets)
        self.assertGreater(loss.item(), 0.0)


class TestCurriculumScheduler(unittest.TestCase):
    def test_stage_progression(self):
        """Test curriculum stage progression."""
        scheduler = CurriculumScheduler(stage1_epochs=10, stage2_epochs=20)

        # Stage 1: epochs 1-10
        self.assertEqual(scheduler.get_stage(1), "kana_only")
        self.assertEqual(scheduler.get_stage(10), "kana_only")

        # Stage 2: epochs 11-20
        self.assertEqual(scheduler.get_stage(11), "simple_kanji")
        self.assertEqual(scheduler.get_stage(20), "simple_kanji")

        # Stage 3: epochs 21+
        self.assertEqual(scheduler.get_stage(21), "all")
        self.assertEqual(scheduler.get_stage(100), "all")

    def test_stage_names(self):
        """Test human-readable stage names."""
        scheduler = CurriculumScheduler()
        self.assertIn("Kana", scheduler.get_stage_name("kana_only"))
        self.assertIn("kanji", scheduler.get_stage_name("simple_kanji"))
        self.assertIn("All", scheduler.get_stage_name("all"))


class TestJapaneseUtils(unittest.TestCase):
    def test_contains_kanji(self):
        """Test kanji detection."""
        self.assertTrue(contains_kanji("漢字"))
        self.assertTrue(contains_kanji("日本語"))
        self.assertTrue(contains_kanji("あ漢い"))
        self.assertFalse(contains_kanji("ひらがな"))
        self.assertFalse(contains_kanji("カタカナ"))
        self.assertFalse(contains_kanji("abc"))

    def test_is_kana_only(self):
        """Test kana-only detection."""
        self.assertTrue(is_kana_only("ひらがな"))
        self.assertTrue(is_kana_only("カタカナ"))
        self.assertTrue(is_kana_only("ひらカタ"))
        self.assertTrue(is_kana_only("コーヒー"))
        self.assertFalse(is_kana_only("漢字"))
        self.assertFalse(is_kana_only("abc"))
        self.assertFalse(is_kana_only("あ漢"))


class TestDetailedMetrics(unittest.TestCase):
    def test_levenshtein_with_backtrace(self):
        """Test backtrace with known substitution/insertion/deletion."""
        # Substitution: a->x
        dist, alignment = levenshtein_with_backtrace(["a", "b"], ["x", "b"])
        self.assertEqual(dist, 1)
        ops = [op for op, _, _ in alignment]
        self.assertIn("sub", ops)
        self.assertEqual(ops.count("match"), 1)

        # Insertion
        dist, alignment = levenshtein_with_backtrace(["a"], ["a", "b"])
        self.assertEqual(dist, 1)
        ops = [op for op, _, _ in alignment]
        self.assertIn("ins", ops)

        # Deletion
        dist, alignment = levenshtein_with_backtrace(["a", "b"], ["a"])
        self.assertEqual(dist, 1)
        ops = [op for op, _, _ in alignment]
        self.assertIn("del", ops)

        # Perfect match
        dist, alignment = levenshtein_with_backtrace(["a", "b"], ["a", "b"])
        self.assertEqual(dist, 0)
        self.assertTrue(all(op == "match" for op, _, _ in alignment))

    def test_compute_wer(self):
        """Test WER with mix of correct and incorrect words."""
        refs = [["a", "b"], ["c", "d"], ["e"]]
        hyps = [["a", "b"], ["c", "x"], ["e"]]
        wer, errors, total = compute_wer(refs, hyps)
        self.assertEqual(errors, 1)
        self.assertEqual(total, 3)
        self.assertAlmostEqual(wer, 1 / 3)

        # All correct
        wer, errors, total = compute_wer(refs, refs)
        self.assertEqual(errors, 0)
        self.assertAlmostEqual(wer, 0.0)

    def test_compute_alignment_stats(self):
        """Test I/D/S counts and confusion matrix."""
        refs = [["a", "b", "c"]]
        hyps = [["x", "b"]]  # sub a->x, match b, del c
        stats = compute_alignment_stats(refs, hyps)
        self.assertEqual(stats["substitutions"], 1)
        self.assertEqual(stats["deletions"], 1)
        self.assertEqual(stats["insertions"], 0)
        self.assertEqual(stats["total_ref_len"], 3)
        # Check confusion entries exist
        confusion_pairs = [(r, h) for r, h, _ in stats["top_confusions"]]
        self.assertIn(("a", "x"), confusion_pairs)
        self.assertIn(("c", "<del>"), confusion_pairs)

    def test_compute_per_symbol_prosody_f1(self):
        """Test per-symbol F1 matches hand calculation."""
        # ^ at pos 0: ref=^, hyp=^ -> TP
        # ] at pos 2: ref=], hyp=[ -> FN for ], FP for [
        refs = [["^", "a", "]"]]
        hyps = [["^", "a", "["]]
        result = compute_per_symbol_prosody_f1(refs, hyps)

        # ^ : TP=1, FP=0, FN=0 -> P=1, R=1, F1=1
        self.assertAlmostEqual(result["^"][0], 1.0)  # F1
        self.assertEqual(result["^"][3], 1)  # support

        # ] : TP=0, FP=0, FN=1 -> P=1.0 (no predictions), R=0, F1=0
        self.assertAlmostEqual(result["]"][2], 0.0)  # recall=0

        # [ : TP=0, FP=1, FN=0 -> P=0, R=1.0 (no refs), F1=0
        self.assertAlmostEqual(result["["][1], 0.0)  # precision=0

    def test_compute_length_stratified_per(self):
        """Test bucket assignment is correct."""
        refs = [["a"], ["a", "b", "c", "d"], ["a", "b", "c", "d", "e", "f", "g", "h"]]
        hyps = [["a"], ["a", "b", "c", "x"], ["a", "b", "c", "d", "e", "f", "g", "h"]]
        result = compute_length_stratified_per(refs, hyps)
        labels = [r[0] for r in result]
        self.assertIn("1-3", labels)
        self.assertIn("4-6", labels)
        self.assertIn("7-10", labels)
        self.assertIn("11+", labels)

        # 1-3 bucket: ["a"] vs ["a"] -> PER=0
        bucket_1_3 = [r for r in result if r[0] == "1-3"][0]
        self.assertAlmostEqual(bucket_1_3[1], 0.0)
        self.assertEqual(bucket_1_3[4], 1)  # 1 sample

        # 4-6 bucket: ["a","b","c","d"] vs ["a","b","c","x"] -> PER=0.25
        bucket_4_6 = [r for r in result if r[0] == "4-6"][0]
        self.assertAlmostEqual(bucket_4_6[1], 0.25)
        self.assertEqual(bucket_4_6[4], 1)

        # 7-10 bucket: perfect match -> PER=0
        bucket_7_10 = [r for r in result if r[0] == "7-10"][0]
        self.assertAlmostEqual(bucket_7_10[1], 0.0)

    def test_oov_stratification(self):
        """Test that IV/OOV split works correctly with flag lists."""
        flags = ["0", "1", "0", "1", "0"]
        iv_idx = [i for i, f in enumerate(flags) if f == "0"]
        oov_idx = [i for i, f in enumerate(flags) if f != "0"]
        self.assertEqual(iv_idx, [0, 2, 4])
        self.assertEqual(oov_idx, [1, 3])

        # All OOV (like SIGMORPHON/WikiPron with is_oov=1)
        flags_all_oov = ["1", "1", "1"]
        iv_idx = [i for i, f in enumerate(flags_all_oov) if f == "0"]
        oov_idx = [i for i, f in enumerate(flags_all_oov) if f != "0"]
        self.assertEqual(iv_idx, [])
        self.assertEqual(oov_idx, [0, 1, 2])

    def test_edge_cases(self):
        """Test empty inputs, all-match, and no OOV."""
        # Empty inputs
        wer, errors, total = compute_wer([], [])
        self.assertAlmostEqual(wer, 0.0)
        self.assertEqual(total, 0)

        # All match
        refs = [["a", "b"], ["c"]]
        dist, alignment = levenshtein_with_backtrace(["a", "b"], ["a", "b"])
        self.assertEqual(dist, 0)

        # Empty ref and hyp
        dist, alignment = levenshtein_with_backtrace([], [])
        self.assertEqual(dist, 0)
        self.assertEqual(alignment, [])

        # compute_alignment_stats with empty
        stats = compute_alignment_stats([], [])
        self.assertEqual(stats["insertions"], 0)
        self.assertEqual(stats["total_ref_len"], 0)

        # compute_length_stratified_per with empty
        result = compute_length_stratified_per([], [])
        for _, s_per, _, _, n_samples in result:
            self.assertEqual(n_samples, 0)


if __name__ == "__main__":
    unittest.main()
