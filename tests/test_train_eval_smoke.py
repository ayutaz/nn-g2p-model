import os
import tempfile
import unittest
from pathlib import Path

import yaml

from scripts.train import train_g2p, eval_g2p


def _write_vocab(path: Path, tokens):
    path.write_text("\n".join(tokens) + "\n", encoding="utf-8")


def _write_tsv(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        f.write("lang\tgrapheme\tphones\tprosody_or_stress\tis_oov\n")
        for row in rows:
            f.write("\t".join(row) + "\n")


class TestTrainEvalSmoke(unittest.TestCase):
    def test_train_and_eval_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_tsv = tmp_path / "train.tsv"
            dev_tsv = tmp_path / "dev.tsv"
            test_tsv = tmp_path / "test.tsv"

            rows = [
                ["en", "CAT", "k ae t", "1", "0"],
                ["en", "DOG", "d ao g", "1", "0"],
                ["en", "BAT", "b ae t", "1", "0"],
                ["en", "BAD", "b ae d", "1", "1"],
            ]
            _write_tsv(train_tsv, rows)
            _write_tsv(dev_tsv, rows[:2])
            _write_tsv(test_tsv, rows[2:])

            vocab_dir = tmp_path / "vocab"
            vocab_dir.mkdir()
            _write_vocab(
                vocab_dir / "grapheme.txt",
                ["<pad>", "<unk>", "<s>", "</s>", "C", "A", "T", "D", "O", "G", "B"],
            )
            _write_vocab(
                vocab_dir / "phones.txt",
                ["<pad>", "<unk>", "<s>", "</s>", "k", "ae", "t", "d", "ao", "g", "b"],
            )
            _write_vocab(
                vocab_dir / "stress.txt",
                ["<pad>", "<unk>", "<s>", "</s>", "0", "1", "2"],
            )

            config = {
                "seed": 13,
                "device": "cpu",
                "lang": "en",
                "data": {
                    "train_tsv": str(train_tsv),
                    "dev_tsv": str(dev_tsv),
                    "test_tsv": str(test_tsv),
                    "max_samples": 0,
                    "num_workers": 0,
                    "shuffle": True,
                },
                "vocab": {
                    "grapheme": str(vocab_dir / "grapheme.txt"),
                    "phones": str(vocab_dir / "phones.txt"),
                    "prosody_or_stress": str(vocab_dir / "stress.txt"),
                },
                "model": {
                    "d_model": 32,
                    "nhead": 2,
                    "num_encoder_layers": 1,
                    "num_decoder_layers": 1,
                    "dim_feedforward": 64,
                    "dropout": 0.0,
                },
                "train": {
                    "batch_size": 2,
                    "epochs": 1,
                    "lr": 0.001,
                    "weight_decay": 0.0,
                    "label_smoothing": 0.0,
                    "grad_clip": 0.0,
                    "max_steps": 2,
                    "loss_weights": {"phones": 1.0, "prosody_or_stress": 1.0},
                    "log_every": 1,
                    "save_dir": str(tmp_path / "ckpt"),
                    "save_name": "model.pt",
                    "wandb": {"enabled": False},
                },
                "decode": {"max_len": 16},
            }

            cfg_path = tmp_path / "config.yaml"
            cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")

            argv_backup = os.sys.argv[:]
            try:
                os.sys.argv = ["train_g2p.py", "--config", str(cfg_path)]
                train_g2p.main()

                ckpt_path = Path(config["train"]["save_dir"]) / config["train"]["save_name"]
                self.assertTrue(ckpt_path.exists())

                out_path = tmp_path / "hyp.tsv"
                os.sys.argv = [
                    "eval_g2p.py",
                    "--config",
                    str(cfg_path),
                    "--checkpoint",
                    str(ckpt_path),
                    "--split",
                    "dev",
                    "--out",
                    str(out_path),
                ]
                eval_g2p.main()
                self.assertTrue(out_path.exists())
            finally:
                os.sys.argv = argv_backup


if __name__ == "__main__":
    unittest.main()
