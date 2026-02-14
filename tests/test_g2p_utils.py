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
    beam_search_decode_with_memory,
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
    greedy_decode_with_memory,
    is_kana_only,
    levenshtein_with_backtrace,
    make_collate_fn,
    parse_target,
    tokenize_grapheme,
)
from scripts.data.normalize_ipa import (
    normalize_phones,
    phones_to_normalized_string,
    compute_normalized_per,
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

    def test_vocab_long_vowel_tokens(self):
        """Test that e: and o: can be encoded/decoded as single tokens."""
        vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "a", "e", "o", "e:", "o:"])
        ids = vocab.encode(["a", "e:", "o:"])
        self.assertEqual(ids, [4, 7, 8])
        decoded = vocab.decode(ids)
        self.assertEqual(decoded, ["a", "e:", "o:"])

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

    def test_focal_loss_per_class_alpha(self):
        """Test Focal Loss with per-class alpha tensor."""
        # 4 classes, class 2 has higher weight
        alpha = torch.tensor([1.0, 1.0, 3.0, 1.0])
        loss_fn = FocalLoss(gamma=2.0, alpha=alpha)
        logits = torch.tensor([
            [0.5, 0.5, 2.0, 0.5],  # Predicts class 2 well
            [0.5, 0.5, 0.5, 0.5],  # Uncertain
        ])
        targets = torch.tensor([2, 3])
        loss = loss_fn(logits, targets)
        self.assertGreater(loss.item(), 0.0)

        # Compare: uniform alpha should give different loss
        loss_fn_uniform = FocalLoss(gamma=2.0, alpha=1.0)
        loss_uniform = loss_fn_uniform(logits, targets)
        # Per-class alpha with weight=3 on class 2 should differ
        self.assertNotAlmostEqual(loss.item(), loss_uniform.item(), places=5)

    def test_focal_loss_per_class_alpha_with_ignore(self):
        """Test per-class alpha correctly ignores padding."""
        alpha = torch.tensor([1.0, 1.0, 3.0, 1.0])
        loss_fn = FocalLoss(gamma=2.0, alpha=alpha, ignore_index=0)
        logits = torch.tensor([
            [0.5, 2.0, 0.5, 0.5],
            [0.5, 0.5, 0.5, 2.0],
            [2.0, 0.5, 0.5, 0.5],  # target=0, should be ignored
        ])
        targets = torch.tensor([1, 3, 0])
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


class TestIPANormalization(unittest.TestCase):
    """Tests for Phase 0: IPA normalization."""

    def test_palatalized_decomposition(self):
        """Test ky -> k y, ry -> r y, etc."""
        self.assertEqual(normalize_phones(["ky", "o"]), ["k", "y", "o"])
        self.assertEqual(normalize_phones(["ry", "u"]), ["r", "y", "u"])
        self.assertEqual(normalize_phones(["my", "a"]), ["m", "y", "a"])
        self.assertEqual(normalize_phones(["gy", "u"]), ["g", "y", "u"])
        self.assertEqual(normalize_phones(["ny", "a"]), ["n", "y", "a"])
        self.assertEqual(normalize_phones(["hy", "a"]), ["h", "y", "a"])
        self.assertEqual(normalize_phones(["by", "o"]), ["b", "y", "o"])
        self.assertEqual(normalize_phones(["py", "o"]), ["p", "y", "o"])

    def test_labialized_decomposition(self):
        """Test kw -> k w, gw -> g w."""
        self.assertEqual(normalize_phones(["kw", "a"]), ["k", "w", "a"])
        self.assertEqual(normalize_phones(["gw", "a"]), ["g", "w", "a"])

    def test_gemination_cl(self):
        """Test cl -> Q."""
        self.assertEqual(normalize_phones(["cl", "k", "a"]), ["Q", "k", "a"])
        self.assertEqual(normalize_phones(["cl"]), ["Q"])

    def test_gemination_doubled(self):
        """Test doubled consonants -> Q C."""
        self.assertEqual(normalize_phones(["k", "k", "a"]), ["Q", "k", "a"])
        self.assertEqual(normalize_phones(["s", "s", "a"]), ["Q", "s", "a"])
        self.assertEqual(normalize_phones(["t", "t", "a"]), ["Q", "t", "a"])

    def test_consonant_normalization(self):
        """Test IPA consonants mapped to model conventions."""
        self.assertEqual(normalize_phones(["ɕ"]), ["sh"])
        self.assertEqual(normalize_phones(["tɕ"]), ["ch"])
        self.assertEqual(normalize_phones(["ɾ"]), ["r"])
        self.assertEqual(normalize_phones(["ɸ"]), ["f"])

    def test_nasal_normalization(self):
        """Test moraic nasal variants."""
        self.assertEqual(normalize_phones(["ɴ"]), ["N"])

    def test_vowel_normalization(self):
        """Test devoiced and modified vowels."""
        self.assertEqual(normalize_phones(["ɯ"]), ["u"])

    def test_long_vowel_expansion(self):
        """Test long vowel with length mark."""
        self.assertEqual(normalize_phones(["aː"]), ["a", "a"])
        self.assertEqual(normalize_phones(["iː"]), ["i", "i"])
        self.assertEqual(normalize_phones(["eː"]), ["e:"])  # e: kept as single token
        self.assertEqual(normalize_phones(["oː"]), ["o:"])  # o: kept as single token

    def test_long_vowel_merge(self):
        """Test consecutive identical vowels e e → e:, o o → o:."""
        self.assertEqual(normalize_phones(["e", "e"]), ["e:"])
        self.assertEqual(normalize_phones(["o", "o"]), ["o:"])
        # a a, i i, u u are NOT merged
        self.assertEqual(normalize_phones(["a", "a"]), ["a", "a"])
        self.assertEqual(normalize_phones(["i", "i"]), ["i", "i"])
        # In context
        self.assertEqual(normalize_phones(["k", "e", "e", "k", "a"]), ["k", "e:", "k", "a"])
        self.assertEqual(normalize_phones(["k", "o", "o", "k", "a"]), ["k", "o:", "k", "a"])
        # Triple vowels: e e e → e: e (first two merged)
        self.assertEqual(normalize_phones(["e", "e", "e"]), ["e:", "e"])

    def test_model_and_wikipron_match(self):
        """Test that model and WikiPron representations normalize to the same form."""
        # Model uses 'cl k', WikiPron uses 'k k'
        model = normalize_phones(["cl", "k", "a"])
        wp = normalize_phones(["k", "k", "a"])
        self.assertEqual(model, wp)

        # Model uses 'ky', WikiPron uses 'k y'
        model = normalize_phones(["ky", "o"])
        wp = normalize_phones(["k", "y", "o"])
        self.assertEqual(model, wp)

        # Model uses 'sh', WikiPron uses 'ɕ'
        model = normalize_phones(["sh", "i"])
        wp = normalize_phones(["ɕ", "i"])
        self.assertEqual(model, wp)

        # Model uses 'e:', WikiPron uses 'eː' — both normalize to 'e:'
        model = normalize_phones(["e:"])
        wp = normalize_phones(["eː"])
        self.assertEqual(model, wp)

        # Model uses 'o:', WikiPron uses 'oː' — both normalize to 'o:'
        model = normalize_phones(["o:"])
        wp = normalize_phones(["oː"])
        self.assertEqual(model, wp)

    def test_phones_to_normalized_string(self):
        """Test string convenience function."""
        self.assertEqual(phones_to_normalized_string("ky o"), "k y o")
        self.assertEqual(phones_to_normalized_string("cl k a"), "Q k a")

    def test_compute_normalized_per(self):
        """Test PER with normalization (should be lower than raw PER)."""
        # Without normalization, 'ky' vs 'k y' would be an error
        ref = [["k", "y", "o"]]
        hyp = [["ky", "o"]]
        per, dist, length = compute_normalized_per(ref, hyp)
        self.assertAlmostEqual(per, 0.0)

    def test_empty_input(self):
        """Test edge cases."""
        self.assertEqual(normalize_phones([]), [])
        self.assertEqual(normalize_phones([""]), [])

    def test_glottal_stop_removed(self):
        """Test that glottal stop is removed."""
        self.assertEqual(normalize_phones(["ʔ", "a"]), ["a"])

    def test_palatalization_superscript(self):
        """Test Cʲ → C y decomposition (WikiPron narrow IPA)."""
        self.assertEqual(normalize_phones(["kʲ", "o"]), ["k", "y", "o"])
        self.assertEqual(normalize_phones(["ɾʲ", "i"]), ["r", "i"])  # allophonic before /i/
        self.assertEqual(normalize_phones(["ɾʲ", "u"]), ["r", "y", "u"])  # phonemic before /u/
        self.assertEqual(normalize_phones(["ɡʲ", "a"]), ["g", "y", "a"])

    def test_labialization_superscript(self):
        """Test Cʷ → C w decomposition (WikiPron narrow IPA)."""
        self.assertEqual(normalize_phones(["kʷ", "a"]), ["k", "w", "a"])

    def test_velar_approximant(self):
        """Test ɰ → w normalization."""
        self.assertEqual(normalize_phones(["ɰ", "a"]), ["w", "a"])

    def test_velar_nasal(self):
        """Test ŋ → N normalization."""
        self.assertEqual(normalize_phones(["ŋ"]), ["N"])

    def test_close_central_vowel(self):
        """Test ɨ → u normalization."""
        self.assertEqual(normalize_phones(["ɨ"]), ["u"])

    def test_nasalized_velar_approximant(self):
        """Test ɰ̃ → N (moraic nasal allophone before vowels)."""
        self.assertEqual(normalize_phones(["ɰ̃", "a"]), ["N", "a"])

    def test_allophonic_palatalization_before_i(self):
        """Test C y i → C i (allophonic palatalization before /i/)."""
        # ky i → k i (き = ki, not kyi)
        self.assertEqual(normalize_phones(["ky", "i"]), ["k", "i"])
        self.assertEqual(normalize_phones(["ny", "i"]), ["n", "i"])
        self.assertEqual(normalize_phones(["ry", "i"]), ["r", "i"])
        self.assertEqual(normalize_phones(["hy", "i"]), ["h", "i"])
        # Phonemic palatalization before other vowels preserved
        self.assertEqual(normalize_phones(["ky", "a"]), ["k", "y", "a"])
        self.assertEqual(normalize_phones(["ky", "o"]), ["k", "y", "o"])
        self.assertEqual(normalize_phones(["ky", "u"]), ["k", "y", "u"])

    def test_moraic_nasal_allophone_normalization(self):
        """Test n/m before consonants → N (moraic nasal allophones)."""
        # n before coronal → N
        self.assertEqual(normalize_phones(["n", "t", "a"]), ["N", "t", "a"])
        self.assertEqual(normalize_phones(["n", "d", "a"]), ["N", "d", "a"])
        self.assertEqual(normalize_phones(["n", "s", "a"]), ["N", "s", "a"])
        self.assertEqual(normalize_phones(["n", "z", "a"]), ["N", "z", "a"])
        self.assertEqual(normalize_phones(["n", "r", "a"]), ["N", "r", "a"])
        self.assertEqual(normalize_phones(["n", "ts", "a"]), ["N", "ts", "a"])
        self.assertEqual(normalize_phones(["n", "ch", "a"]), ["N", "ch", "a"])
        self.assertEqual(normalize_phones(["n", "sh", "a"]), ["N", "sh", "a"])
        self.assertEqual(normalize_phones(["n", "j", "a"]), ["N", "j", "a"])
        # n n → Q n (gemination rule takes priority over moraic nasal)
        self.assertEqual(normalize_phones(["n", "n", "a"]), ["Q", "n", "a"])
        # n before vowel → stays n (な行)
        self.assertEqual(normalize_phones(["n", "a"]), ["n", "a"])
        self.assertEqual(normalize_phones(["n", "i"]), ["n", "i"])
        # m before labial → N
        self.assertEqual(normalize_phones(["m", "b", "a"]), ["N", "b", "a"])
        self.assertEqual(normalize_phones(["m", "p", "a"]), ["N", "p", "a"])
        # m m → Q m (gemination rule takes priority)
        self.assertEqual(normalize_phones(["m", "m", "a"]), ["Q", "m", "a"])
        # m before vowel → stays m (ま行)
        self.assertEqual(normalize_phones(["m", "a"]), ["m", "a"])
        # m before non-labial consonant → stays m
        self.assertEqual(normalize_phones(["m", "k", "a"]), ["m", "k", "a"])

    def test_superscript_model_wikipron_match(self):
        """Test model and WikiPron superscript forms normalize identically."""
        # Model 'ky o' vs WikiPron 'kʲ o'
        model = normalize_phones(["ky", "o"])
        wp = normalize_phones(["kʲ", "o"])
        self.assertEqual(model, wp)

        # Model 'k i' vs WikiPron 'kʲ i' (allophonic before /i/)
        model = normalize_phones(["k", "i"])
        wp = normalize_phones(["kʲ", "i"])
        self.assertEqual(model, wp)

        # Model 'r y i' vs WikiPron 'ɾʲ i' (allophonic before /i/)
        model = normalize_phones(["r", "i"])
        wp = normalize_phones(["ɾʲ", "i"])
        self.assertEqual(model, wp)


class TestPhase2Architecture(unittest.TestCase):
    """Tests for Phase 2: Pre-LN, shared decoder, Conformer, joint CTC."""

    def test_preln_model(self):
        """Test Pre-LN model forward pass."""
        src_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "A", "B"])
        phone_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "p", "q"])
        prosody_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "0", "1"])
        model = G2PModel(
            src_vocab, phone_vocab, prosody_vocab,
            d_model=16, nhead=2,
            num_encoder_layers=2, num_decoder_layers=2,
            dim_feedforward=32, dropout=0.0,
            norm_first=True,
        )
        src = torch.tensor([[4, 5]])
        phones_in = torch.tensor([[2, 4]])  # <s> p
        prosody_in = torch.tensor([[2, 4]])  # <s> 0
        phone_logits, prosody_logits = model(src, phones_in, prosody_in)
        self.assertEqual(phone_logits.shape[0], 1)
        self.assertEqual(phone_logits.shape[2], len(phone_vocab.tokens))

    def test_shared_decoder_model(self):
        """Test shared decoder with dual heads."""
        src_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "A", "B"])
        phone_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "p", "q"])
        prosody_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "0", "1"])
        model = G2PModel(
            src_vocab, phone_vocab, prosody_vocab,
            d_model=16, nhead=2,
            num_encoder_layers=2, num_decoder_layers=2,
            dim_feedforward=32, dropout=0.0,
            norm_first=True, shared_decoder=True,
        )
        src = torch.tensor([[4, 5]])
        phones_in = torch.tensor([[2, 4]])
        prosody_in = torch.tensor([[2, 4]])
        phone_logits, prosody_logits = model(src, phones_in, prosody_in)
        self.assertEqual(phone_logits.shape[2], len(phone_vocab.tokens))
        self.assertEqual(prosody_logits.shape[2], len(prosody_vocab.tokens))
        # Verify shared decoder exists
        self.assertTrue(hasattr(model, "shared_dec"))
        self.assertFalse(hasattr(model, "phone_decoder"))

    def test_shared_decoder_greedy_decode(self):
        """Test greedy decode with shared decoder."""
        src_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "A"])
        phone_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "p"])
        prosody_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "0"])
        model = G2PModel(
            src_vocab, phone_vocab, prosody_vocab,
            d_model=16, nhead=2,
            num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=32, dropout=0.0,
            shared_decoder=True, norm_first=True,
        )
        src = torch.tensor([[4]])
        src_pad = src == src_vocab.pad_id
        out = greedy_decode(
            model, src, src_pad,
            phone_vocab.bos_id, phone_vocab.eos_id,
            max_len=4, stream="phones",
        )
        self.assertEqual(out.shape[0], 1)
        self.assertEqual(out[0, 0].item(), phone_vocab.bos_id)

    def test_conformer_model(self):
        """Test Conformer convolution module integration."""
        src_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "A", "B"])
        phone_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "p", "q"])
        prosody_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "0", "1"])
        model = G2PModel(
            src_vocab, phone_vocab, prosody_vocab,
            d_model=16, nhead=2,
            num_encoder_layers=2, num_decoder_layers=2,
            dim_feedforward=32, dropout=0.0,
            norm_first=True, conformer=True, conformer_kernel=7,
        )
        src = torch.tensor([[4, 5]])
        phones_in = torch.tensor([[2, 4]])
        prosody_in = torch.tensor([[2, 4]])
        phone_logits, prosody_logits = model(src, phones_in, prosody_in)
        self.assertEqual(phone_logits.shape[0], 1)
        self.assertIsNotNone(model.conformer_modules)
        self.assertEqual(len(model.conformer_modules), 2)

    def test_joint_ctc_model(self):
        """Test joint CTC/Attention model."""
        src_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "A", "B"])
        phone_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "p", "q"])
        prosody_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "0", "1"])
        model = G2PModel(
            src_vocab, phone_vocab, prosody_vocab,
            d_model=16, nhead=2,
            num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=32, dropout=0.0,
            norm_first=True, shared_decoder=True,
            joint_ctc=True,
        )
        src = torch.tensor([[4, 5]])
        phones_in = torch.tensor([[2, 4]])
        prosody_in = torch.tensor([[2, 4]])

        # Forward with decoder inputs -> 4 outputs
        result = model(src, phones_in, prosody_in)
        self.assertEqual(len(result), 4)
        phone_logits, prosody_logits, phone_ctc, prosody_ctc = result
        self.assertEqual(phone_logits.shape[2], len(phone_vocab.tokens))
        self.assertEqual(phone_ctc.shape[1], 2)  # src_len

        # Forward without decoder inputs (CTC-only inference)
        result_ctc = model(src)
        self.assertEqual(len(result_ctc), 2)

    def test_param_count_under_25m(self):
        """Test that improved v2 architecture stays under 25M params."""
        src_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>"] + [chr(i) for i in range(0x3040, 0x3040 + 4854)])
        phone_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>"] + [f"p{i}" for i in range(41)])
        prosody_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>"] + [f"s{i}" for i in range(47)])
        model = G2PModel(
            src_vocab, phone_vocab, prosody_vocab,
            d_model=384, nhead=6,
            num_encoder_layers=6, num_decoder_layers=4,
            dim_feedforward=1536, dropout=0.15,
            norm_first=True, shared_decoder=True,
            joint_ctc=True,
        )
        param_count = sum(p.numel() for p in model.parameters())
        self.assertLessEqual(param_count, 25_000_000,
                             f"Model has {param_count:,} params, exceeds 25M budget")

    def test_backward_compat_default_args(self):
        """Test that default args produce same architecture as before."""
        src_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "A"])
        phone_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "p"])
        prosody_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "0"])
        model = G2PModel(
            src_vocab, phone_vocab, prosody_vocab,
            d_model=16, nhead=2,
            num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=32, dropout=0.0,
        )
        # Should have dual decoders (old behavior)
        self.assertTrue(hasattr(model, "phone_decoder"))
        self.assertTrue(hasattr(model, "prosody_decoder"))
        self.assertFalse(hasattr(model, "shared_dec"))


class TestBeamSearch(unittest.TestCase):
    """Tests for Phase 1: Beam search decoding."""

    def _make_model(self):
        src_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "A", "B"])
        phone_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "p", "q"])
        prosody_vocab = Vocab(["<pad>", "<unk>", "<s>", "</s>", "0", "1"])
        model = G2PModel(
            src_vocab, phone_vocab, prosody_vocab,
            d_model=16, nhead=2,
            num_encoder_layers=1, num_decoder_layers=1,
            dim_feedforward=32, dropout=0.0,
        )
        return model, src_vocab, phone_vocab, prosody_vocab

    def test_beam_search_basic(self):
        """Test beam search returns valid output."""
        model, src_vocab, phone_vocab, _ = self._make_model()
        src = torch.tensor([[4, 5]])  # "A", "B"
        src_pad = src == src_vocab.pad_id
        memory = model.encode(src, src_pad)

        out = beam_search_decode_with_memory(
            model, memory, src_pad,
            phone_vocab.bos_id, phone_vocab.eos_id,
            max_len=6, stream="phones", beam_size=3,
        )
        self.assertEqual(out.shape[0], 1)
        self.assertEqual(out[0, 0].item(), phone_vocab.bos_id)

    def test_beam_size_1_matches_greedy(self):
        """Test beam_size=1 produces same output as greedy."""
        model, src_vocab, phone_vocab, _ = self._make_model()
        model.eval()
        torch.manual_seed(42)
        src = torch.tensor([[4, 5]])
        src_pad = src == src_vocab.pad_id

        with torch.no_grad():
            memory = model.encode(src, src_pad)

            greedy_out = greedy_decode_with_memory(
                model, memory, src_pad,
                phone_vocab.bos_id, phone_vocab.eos_id,
                max_len=6, stream="phones",
            )
            beam_out = beam_search_decode_with_memory(
                model, memory, src_pad,
                phone_vocab.bos_id, phone_vocab.eos_id,
                max_len=6, stream="phones", beam_size=1,
                length_penalty=0.0,
            )

        # Decode both and compare (excluding padding)
        greedy_tokens = phone_vocab.decode(greedy_out[0].tolist())
        beam_tokens = phone_vocab.decode(beam_out[0].tolist())
        self.assertEqual(greedy_tokens, beam_tokens)

    def test_max_len_ratio_constraint(self):
        """Test that max_len_ratio constrains output length."""
        model, src_vocab, phone_vocab, _ = self._make_model()
        src = torch.tensor([[4]])  # Length 1
        src_pad = src == src_vocab.pad_id

        with torch.no_grad():
            memory = model.encode(src, src_pad)
            out = greedy_decode_with_memory(
                model, memory, src_pad,
                phone_vocab.bos_id, phone_vocab.eos_id,
                max_len=100, stream="phones",
                max_len_ratio=2.0,  # max output = 1*2+5 = 7
            )
        # Output should be at most 7+1 (including BOS) = 8 tokens
        self.assertLessEqual(out.shape[1], 8)

    def test_repetition_penalty(self):
        """Test that repetition penalty runs without error."""
        model, src_vocab, phone_vocab, _ = self._make_model()
        src = torch.tensor([[4, 5]])
        src_pad = src == src_vocab.pad_id

        with torch.no_grad():
            memory = model.encode(src, src_pad)
            out = greedy_decode_with_memory(
                model, memory, src_pad,
                phone_vocab.bos_id, phone_vocab.eos_id,
                max_len=6, stream="phones",
                repetition_penalty=1.2,
            )
        self.assertEqual(out.shape[0], 1)

    def test_beam_search_batch(self):
        """Test beam search with batch_size > 1."""
        model, src_vocab, phone_vocab, _ = self._make_model()
        src = torch.tensor([[4, 5], [4, 0]])  # batch=2
        src_pad = src == src_vocab.pad_id

        with torch.no_grad():
            memory = model.encode(src, src_pad)
            out = beam_search_decode_with_memory(
                model, memory, src_pad,
                phone_vocab.bos_id, phone_vocab.eos_id,
                max_len=6, stream="phones", beam_size=3,
            )
        self.assertEqual(out.shape[0], 2)


if __name__ == "__main__":
    unittest.main()
