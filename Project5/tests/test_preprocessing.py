"""合成数据检查清洗差分、增强配对、训练隔离与候选选择。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import torch

from scripts.run_preprocessing import PREPROCESS, choose_variant, dev_subsets, subset_scores
from src.baselines import train_head
from src.data import LABELS, Sample
from src.preprocessing import (TEXT_VIEWS, clean_text, epoch_selector, image_views,
                               transform_params)
from src.view_features import token_inputs, view_key


SETTINGS = json.loads(PREPROCESS.read_text(encoding="utf-8"))
AUG = SETTINGS["augmentation"]


class TextViewsTest(unittest.TestCase):
    def test_topic_and_case_controls(self):
        text = "RT @abc: Good!!! #BestDayEver #USATrip https://a.b"
        self.assertEqual(list(TEXT_VIEWS), SETTINGS["text_views"])
        self.assertEqual(clean_text(text, "T0"), text)
        self.assertEqual(clean_text(text, "T1"), "Good")
        self.assertEqual(clean_text(text, "T2a"), "Good BestDayEver USATrip")
        self.assertEqual(clean_text(text, "T2b"), "Good Best Day Ever USA Trip")
        self.assertEqual(clean_text("#BestDayEver", "T1"), "")
        with self.assertRaises(ValueError):
            clean_text(text, "T4")

    def test_factor_removal_and_unrecoverable_symbols(self):
        text = "RT @abc Hi?! 😊 :) #NYTrip https://a.b"
        self.assertEqual(clean_text(text, "T3"), "@USER Hi?! 😊 :) NY Trip HTTPURL")
        self.assertEqual(clean_text(text, "T3-noPunct"), "@USER Hi 😊 :) NY Trip HTTPURL")
        self.assertEqual(clean_text(text, "T3-noEmoji"), "@USER Hi?! NY Trip HTTPURL")
        self.assertEqual(clean_text(text, "T3-noPlaceholders"), "Hi?! 😊 :) NY Trip")
        self.assertEqual(clean_text("???", "T3"), "???")
        self.assertEqual(clean_text("RT @abc :D #HappyDay", "T2a"), "HappyDay")

    def test_fixed_subgroups_and_scoring(self):
        samples = [Mock() for _ in range(3)]
        for sample, text in zip(samples, ("#OneTwo", "a b c d #Five", "a b")):
            sample.read_text.return_value = (text, "utf-8")
        groups = dev_subsets(samples)
        self.assertEqual(groups, {"short_keep": [0, 2], "hashtag": [0, 1]})
        scores = subset_scores(torch.eye(3)[[0, 1, 1]], LABELS, groups)
        self.assertEqual(scores["short_keep"]["accuracy"], 0.5)
        self.assertEqual(scores["hashtag"]["accuracy"], 1)

    def test_truncation_keeps_special_tokens(self):
        tokenizer = Mock(side_effect=[{"input_ids": [[0, 2], [0, 3, 4, 5, 2]]},
                                      {"input_ids": [0, 3, 4, 2]}])
        ids, lengths = token_inputs(tokenizer, ["", "a b c"], 4)
        self.assertEqual(lengths, [2, 5])
        self.assertEqual(ids, [[0, 2], [0, 3, 4, 2]])
        tokenizer.assert_called_with("a b c", max_length=4, truncation=True)


class ImageViewsTest(unittest.TestCase):
    def test_strength_and_independent_seeds(self):
        for key in ["I1", "I2"]:
            strength = AUG[key]
            for g in range(50):
                p = transform_params(str(g), 42, strength)
                self.assertEqual(p, transform_params(str(g), 42, strength))
                self.assertNotEqual(p, transform_params(str(g), 43, strength))
                self.assertGreaterEqual(p[0]**2 + p[1]**2, strength["min_area"])
                self.assertLessEqual(p[0]**2 + p[1]**2, 1)
                self.assertLessEqual(abs(torch.rad2deg(torch.atan2(torch.tensor(p[3]),
                                                                 torch.tensor(p[0])))),
                                     strength["degrees"])

    def test_paired_augmentation_and_flip(self):
        rgb = torch.rand(2, 3, 32, 32)
        original = rgb.clone()
        mean = torch.full((1, 3, 1, 1), 0.5)
        views = list(image_views(rgb, ["1", "2"], AUG, mean))
        self.assertEqual([k for k, _ in views], ["I1", "I2", "I2-blur", "I2-erase"] * 2 + ["I3"])
        torch.testing.assert_close(views[-1][1], rgb.flip(-1))
        torch.testing.assert_close(original, rgb)
        for start in (0, 4):
            strong, blurred, erased = [item[1] for item in views[start+1:start+4]]
            self.assertFalse(torch.equal(strong, blurred))
            diff = (strong != erased).any(dim=1)
            self.assertEqual(diff.sum((1, 2)).tolist(), [144, 144])
            self.assertTrue(torch.all(erased[:, 0][diff] == 0.5))
        for key, view in views:
            self.assertEqual(view.shape, rgb.shape, key)
            self.assertTrue((view >= 0).all() and (view <= 1).all(), key)
        reverse = list(image_views(rgb.flip(0), ["2", "1"], AUG, mean))
        for (_, original_view), (_, reversed_view) in zip(views, reverse):
            torch.testing.assert_close(original_view, reversed_view.flip(0))

    def test_training_schedule_cycles_without_changing_rng_or_text(self):
        base = torch.arange(12).float().reshape(6, 2)
        views = torch.stack([base[:, 1:] + 100, base[:, 1:] + 200], dim=1)
        state = torch.random.get_rng_state()
        select = epoch_selector(views, 42)
        epochs = [select(k, base) for k in (1, 2, 3)]
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(all(torch.equal(x[:, 0], base[:, 0]) for x in epochs))
        actual = torch.stack([x[:, 1] - base[:, 1] for x in epochs]).sort(dim=0).values
        torch.testing.assert_close(actual, torch.tensor([0., 100., 200.])[:, None].expand(3, 6))
        torch.testing.assert_close(select(4, base), epochs[0])
        torch.testing.assert_close(epoch_selector(views[:, :1], 42, 0)(1, base), base)
        torch.testing.assert_close(epoch_selector(views[:, :1], 42, 1)(1, base)[:, 1], base[:, 1]+100)
        with self.assertRaises(ValueError):
            select(1, torch.cat([base, base]))

    def test_callback_never_sees_dev(self):
        x = torch.arange(27).float().reshape(9, 3)
        x[6:] += 3000
        config = dict(seed=42, hidden_dim=8, dropout=0.2, learning_rate=0.001, batch_size=3,
                      weight_decay=0.01, max_epochs=2, patience=2)
        calls = []

        def augment(epoch, rows):
            torch.testing.assert_close(rows, x[:6])
            calls.append(epoch)
            return rows + 1

        args = (x, LABELS * 2, LABELS, config, torch.device("cpu"))
        state, probs, _, _ = train_head(*args, epoch_features=augment)
        self.assertEqual(calls, [1, 2])
        torch.testing.assert_close(state["mean"], x[:6].mean(0))
        self.assertEqual(probs.shape, (3, 3))
        with self.assertRaises(ValueError):
            train_head(*args, epoch_features=lambda epoch, rows: rows[:-1])

    def test_cache_includes_augmentation_seed_and_strength(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "dummy"
            path.write_bytes(b"image")
            sample = Sample("1", "positive", path, path)

            def key(aug):
                return view_key([sample], "image", aug, {"batch_size": 1, "image": {}}, "s", "cpu")

            self.assertNotEqual(key(AUG), key(dict(AUG, view_seeds=[43, 44])))
            self.assertNotEqual(key(AUG), key(dict(AUG, erase_area=0.12)))

    def test_ti_excludes_reference_and_uses_declared_tolerance(self):
        rows = {name: {"scores": {"macro_f1": f, "accuracy": acc}}
                for name, f, acc in [("base", 1, 1), ("a", 0.60, 0.70),
                                     ("b", 0.598, 0.72), ("c", 0.59, 0.75)]}
        self.assertEqual(choose_variant(rows, ["a", "b", "c"], 0.005), "b")
        self.assertEqual(choose_variant(rows, ["a", "b", "c"], 0), "a")
