"""用手算例验证三类顺序、分母为零和按编号配对。"""

import unittest

from src.metrics import LABEL_TO_ID, evaluate, evaluate_by_guid


class MetricTests(unittest.TestCase):
    def test_hand_calculation(self):
        self.assertEqual(LABEL_TO_ID, {"positive": 0, "neutral": 1, "negative": 2})
        p, u, n = "positive", "neutral", "negative"
        metrics = evaluate([p, p, p, u, u, n], [p, p, u, p, u, u])
        self.assertEqual(metrics["confusion_matrix"], [[2, 1, 0], [1, 1, 0], [0, 1, 0]])
        self.assertEqual(metrics["n"], 6)
        self.assertAlmostEqual(metrics["accuracy"], 1/2)
        self.assertAlmostEqual(metrics["macro_f1"], 16/45)
        self.assertAlmostEqual(metrics["weighted_f1"], 7/15)
        neutral = metrics["per_class"][u]
        self.assertEqual(neutral["support"], 2)
        self.assertAlmostEqual(neutral["precision"], 1/3)
        self.assertAlmostEqual(neutral["recall"], 1/2)
        self.assertAlmostEqual(neutral["f1"], 2/5)
        self.assertEqual(metrics["per_class"][n]["precision"], 0)

    def test_absent_classes(self):
        metrics = evaluate(["positive"], ["positive"])
        self.assertEqual(metrics["weighted_f1"], 1)
        self.assertEqual(metrics["macro_f1"], 1/3)
        self.assertEqual(metrics["per_class"]["neutral"]["support"], 0)
        self.assertEqual(metrics["per_class"]["negative"]["recall"], 0)

    def test_guid_alignment(self):
        truth = {"9": "neutral", "2": "positive", "7": "negative"}
        self.assertEqual(evaluate_by_guid(truth, dict(reversed(truth.items())))["macro_f1"], 1)
        with self.assertRaises(ValueError):
            evaluate_by_guid(truth, {"1": "neutral", "2": "positive", "7": "negative"})

    def test_invalid_input(self):
        for truth, pred in [([], []), (["positive"], []), (["null"], ["positive"]),
                            (["negative"], [None]), (["neutral"], ["Positive"])]:
            with self.subTest(truth=truth, pred=pred), self.assertRaises(ValueError):
                evaluate(truth, pred)
