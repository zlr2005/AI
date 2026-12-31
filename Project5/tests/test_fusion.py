"""只使用合成向量和标签，测试 M3、M4 与 D1 的边界。"""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts.run_fusion import FUSION_CONFIG, evaluate_late, fit_split, overlap_scores
from src.data import LABELS
from src.fusion import EarlyFusionHead, control_order, late_fusion, select_weight


class FusionTests(unittest.TestCase):
    def test_concat_projected_modalities_in_order(self):
        x = torch.arange(30, dtype=torch.float32).view(6, 5)
        head = EarlyFusionHead(x, 8, 0, text_dim=2, image_dim=3)
        project = head.net[0]
        expected = torch.cat((project.text(x[:, :2]), project.image(x[:, 2:])), dim=1)
        torch.testing.assert_close(project(x), expected)
        self.assertEqual(head(x).shape, (6, 3))
        with self.assertRaises(ValueError):
            EarlyFusionHead(x, 8, 0, text_dim=2, image_dim=2)

    def test_probability_mixture(self):
        text, image = torch.eye(3), torch.eye(3).roll(1, dims=1)
        for weight, expected in [(1, text), (0, image), (0.5, (text + image) / 2)]:
            torch.testing.assert_close(late_fusion(text, image, weight), expected)
        actual = late_fusion(text, image, 0.7)
        torch.testing.assert_close(actual[0], torch.tensor([0.7, 0.3, 0.0]))
        torch.testing.assert_close(actual.sum(dim=1), torch.ones(3))

    def test_invalid_probabilities_or_weight(self):
        p = torch.eye(3)
        for bad in (p[:2], p[:, :2], p * 0.8, p + float("nan"), p * 2 - p.roll(1, 1)):
            with self.assertRaises(ValueError):
                late_fusion(p, bad, 0.5)
        for alpha in (-0.1, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                late_fusion(p, p, alpha)

    def test_weight_selection_uses_macro_f1_then_tolerance(self):
        rows = [{"alpha": a, "scores": {"macro_f1": f, "accuracy": acc}}
                for a, f, acc in [(0.3, 0.58, 0.90), (0.5, 0.60, 0.72), (0.7, 0.597, 0.74)]]
        self.assertEqual(select_weight(rows, 0), 0.5)
        self.assertEqual(select_weight(rows, 0.005), 0.7)
        self.assertEqual(select_weight(rows + [dict(rows[-1], alpha=0.9)], 0.005), 0.7)

    def test_control_reorders_both_views_and_matches_quota(self):
        labels = dict(zip("abcdef", LABELS * 2))
        order = control_order(list("abc"), list("def"), list("fbd"), list("ace"), labels)
        self.assertEqual(order, [5, 1, 3, 0, 2, 4])
        for train, dev in [("abc", "deX"), ("abf", "dfe"), ("abd", "cef"), ("ab", "cdef")]:
            with self.assertRaises(ValueError):
                control_order(list("abc"), list("def"), list(train), list(dev), labels)

    def test_overlap_counts_rows_and_distinct_groups(self):
        train, dev = {"a": "1"}, {"x": "1", "y": "2", "z": "1"}
        labels = dict(zip(dev, LABELS))
        probs = {"M1": torch.eye(3)[[0, 0, 2]]}
        scores = overlap_scores(train, dev, labels, probs, {"dev": 3, "group": 2})
        self.assertEqual(scores["overlap"]["groups"], 1)
        self.assertEqual(scores["overlap"]["n"], 2)
        self.assertEqual(scores["overlap"]["M1"]["accuracy"], 1)
        self.assertEqual(scores["other"]["M1"]["accuracy"], 0)
        with self.assertRaises(ValueError):
            overlap_scores(train, dev, labels, probs, {"dev": 3, "group": 1})

    def test_independent_scaling_and_saved_predictions(self):
        config = dict(seed=42, hidden_dim=4, dropout=0.2, learning_rate=0.001,
                      batch_size=3, weight_decay=0.01, max_epochs=2, patience=1,
                      text={"dim": 2}, image={"dim": 3})
        encoders = {"text": {"encoder_params": 100}, "image": {"encoder_params": 50}}
        labels = dict(zip("abcdefghi", LABELS * 3))
        ids = list(labels)
        x = torch.arange(45, dtype=torch.float32).view(9, 5)
        x[6:] += 100
        d1 = ids[3:] + ids[:3]
        order = control_order(ids[:6], ids[6:], d1[:6], d1[6:], labels)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            for control, split, rows in [(False, ids, x), (True, d1, x[order])]:
                folder = Path(tmp) / str(control)
                result, probs = fit_split(
                    folder, split[:6], split[6:], labels, rows[:, :2], rows[:, 2:],
                    encoders, config, torch.device("cpu"), d1=control,
                )
                self.assertEqual(set(result), {"M1", "M3"} if control else {"M1", "M2", "M3"})
                state = torch.load(folder / "M3.pt", weights_only=True)
                torch.testing.assert_close(state["mean"], rows[:6].mean(0))
                restored = EarlyFusionHead(rows, 4, 0.2, text_dim=2, image_dim=3)
                restored.load_state_dict(state)
                torch.testing.assert_close(restored.eval()(rows[6:]).softmax(1), probs["M3"])
                if not control:
                    fusion = json.loads(FUSION_CONFIG.read_text(encoding="utf-8"))
                    late = evaluate_late(folder, split[6:], labels, result, probs, fusion)
                    self.assertEqual([r["alpha"] for r in late["candidates"]], [0.3, 0.5, 0.7, 0.9])
                    saved = json.loads((folder / "M4_alpha0.5_dev.json").read_text(encoding="utf-8"))
                    self.assertEqual(saved["ids"], split[6:])
                    self.assertEqual(saved["probability_order"], list(LABELS))
                    torch.testing.assert_close(torch.tensor(saved["probabilities"]),
                                               (probs["M1"] + probs["M2"]) / 2)
