import os
import tempfile
import unittest

import torch

from scripts.train.g2p_utils import (
    G2PModel,
    Sample,
    Vocab,
    compute_per,
    compute_prosody_f1,
    compute_stress_accuracy,
    generate_square_subsequent_mask,
    greedy_decode,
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


if __name__ == "__main__":
    unittest.main()
