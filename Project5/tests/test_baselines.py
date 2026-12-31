"""不依赖课程数据、网络或 GPU 的基线回归测试。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts.download_models import CONFIG, verify
from scripts.run_baselines import check_format, select_ids
from src.baselines import majority_label, train_head
from src.data import LABELS, Sample
from src.features import cache_key, checked_tensor, input_identity, read_cache, tensor_hash


class BaselinesTest(unittest.TestCase):
    def test_smoke_never_reads_dev(self):
        with patch("scripts.run_baselines.load_ids", return_value=list(range(100))) as load:
            train, dev = select_ids(True)
        load.assert_called_once_with("train")
        self.assertEqual((len(train), len(dev)), (24, 8))
        self.assertTrue(set(train).isdisjoint(dev))
        check_format(list(LABELS))

    def test_training_majority(self):
        self.assertEqual(majority_label(["neutral", "positive", "neutral"]), "neutral")
        self.assertEqual(majority_label(["negative", "positive"]), "positive")
        with self.assertRaises(ValueError):
            majority_label(["null"])

    def test_train_only_scaling_and_reproducible_head(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        config.update(hidden_dim=8, max_epochs=3, batch_size=3, patience=1)
        x = torch.arange(27, dtype=torch.float32).view(9, 3)
        x[6:] += 100
        args = (x, list(LABELS) * 2, list(LABELS), config, torch.device("cpu"))
        state, probs, stats, history = train_head(*args)
        self.assertTrue(torch.equal(state["mean"], x[:6].mean(0)))
        self.assertTrue(torch.allclose(probs.sum(1), torch.ones(3)))
        self.assertEqual(stats["best_epoch"], max(history, key=lambda h: h["macro_f1"])["epoch"])
        self.assertTrue(torch.equal(probs, train_head(*args)[1]))
        with self.assertRaises(ValueError):
            train_head(x[:7], *args[1:])

    def test_cache_invalidated_by_bytes_and_order(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.write_bytes(b"alpha")
            b.write_bytes(b"beta")
            samples = [Sample("1", "neutral", a, b), Sample("2", "positive", b, b)]
            before = input_identity(samples, "text")
            before_image = input_identity(samples, "image")
            self.assertNotEqual(before, input_identity(samples[::-1], "text"))
            a.write_bytes(b"other")
            self.assertNotEqual(before, input_identity(samples, "text"))
            self.assertEqual(before_image, input_identity(samples, "image"))

    def test_cache_key_includes_encoder_view_and_split(self):
        args = ("text", {"revision": "v1", "view": "T0"}, "bytes", "split", 32, "cpu")
        for i, replacement in enumerate(("image", {"revision": "v2", "view": "T0"},
                                         "changed", "other", 8, "cuda")):
            self.assertNotEqual(cache_key(*args), cache_key(*args[:i], replacement, *args[i+1:]))
        self.assertNotEqual(cache_key(*args), cache_key("text", {"revision": "v1", "view": "T1"},
                                                        *args[2:]))

    def test_cache_rejects_misalignment_or_corruption(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "features.pt"
            x = torch.eye(2)
            saved = {"ids": ["7", "5"], "key": "v1", "features": x,
                     "sha256": tensor_hash(x), "encoder_params": 100}
            torch.save(saved, path)
            self.assertTrue(torch.equal(read_cache(path, "v1", ["7", "5"], 2)[0], x))
            for key, ids in [("v1", ["5", "7"]), ("v2", ["7", "5"])]:
                with self.assertRaises(ValueError):
                    read_cache(path, key, ids, 2)
            torch.save({**saved, "features": x + 1}, path)
            with self.assertRaises(ValueError):
                read_cache(path, "v1", ["7", "5"], 2)
            with self.assertRaises(ValueError):
                verify(path, "0" * 64)
        for bad in (torch.ones(2, 1), torch.ones(2, 2).double(), torch.full((2, 2), float("nan"))):
            with self.assertRaises(ValueError):
                checked_tensor(bad, 2, 2)
