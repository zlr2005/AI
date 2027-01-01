"""阶段 07 的合成数据回归检查。"""

import unittest

import torch
from torch.nn import functional as F

from src.baselines import train_head
from src.data import Fingerprint, LABELS
from src.robustness import (
    FocalLoss, conflict_groups, equivalence_check, frequency_targets, inverse_weights, unaffected,
)


class RobustnessTests(unittest.TestCase):
    def test_balanced_mass_and_class_order(self):
        labels = [LABELS[i] for i in [0, 0, 2, 0, 1, 2]]
        classes, rows = inverse_weights(labels)
        torch.testing.assert_close(classes, torch.tensor([2/3, 2., 1.]))
        for label in LABELS:
            self.assertAlmostEqual(sum(w.item() for w, y in zip(rows, labels) if y == label), 2, 6)
        with self.assertRaises(ValueError):
            inverse_weights(labels[:3])

    def test_focal_loss_formula(self):
        p = torch.tensor([[0.5, 0.3, 0.2], [0.1, 0.8, 0.1]])
        y = torch.tensor([0, 1])
        pt = torch.tensor([0.5, 0.8])
        torch.testing.assert_close(FocalLoss(2)(p.log(), y), (-(1-pt)**2 * pt.log()).mean())
        torch.testing.assert_close(FocalLoss(0)(p.log(), y), F.cross_entropy(p.log(), y))
        with self.assertRaises(ValueError):
            FocalLoss(-1)

    def test_exact_text_and_pixels_only(self):
        fp = Fingerprint(b"post", b"file", b"rgb")
        rows = [fp, fp._replace(file=b"other"), fp._replace(pixels=b"other"),
                fp._replace(text=b"other"), fp]
        groups = conflict_groups([LABELS[i] for i in (0, 1, 2, 1, 0)], rows)
        self.assertEqual(groups, [[0, 1, 4]])
        self.assertEqual(unaffected(5, groups), [2, 3])
        self.assertEqual(conflict_groups([LABELS[0]] * 5, rows), [])
        self.assertIsNone(equivalence_check(LABELS, []))

    def test_frequency_preserves_mass_and_nonconflicts(self):
        labels = [LABELS[i] for i in [0, 1, 2, 0]]
        groups = [[0, 1, 3]]
        soft = frequency_targets(labels, groups)
        torch.testing.assert_close(soft.sum(0), torch.tensor([2., 1., 1.]))
        torch.testing.assert_close(soft[0], torch.tensor([2/3, 1/3, 0.]))
        torch.testing.assert_close(soft[2], torch.tensor([0., 0., 1.]))
        self.assertLess(max(equivalence_check(labels, groups).values()), 1e-12)

    def test_shared_logits_required(self):
        logits = torch.tensor([[4., 0., 0.], [0., 4., 0.]])
        y = torch.tensor([0, 1])
        soft = frequency_targets(LABELS[:2], [[0, 1]])
        self.assertLess(F.cross_entropy(logits, y), F.cross_entropy(logits, soft))

    def test_smoothing_uniform_component(self):
        z = torch.tensor([[0.1, 0.3, -1.]])
        loss = F.cross_entropy(z, torch.tensor([1]), label_smoothing=0.1)
        target = torch.tensor([[0., 0.9, 0.]]) + 0.1 / 3
        torch.testing.assert_close(loss, F.cross_entropy(z, target))

    def test_sampling_reproducibility_and_guards(self):
        config = dict(seed=42, hidden_dim=4, dropout=0.2, learning_rate=0.001,
                      batch_size=3, weight_decay=0.01, max_epochs=2, patience=1)
        args = (torch.arange(27).float().reshape(9, 3), LABELS * 2, LABELS,
                config, torch.device("cpu"))
        weights = torch.tensor([1., 2., 3.] * 2)
        a = train_head(*args, sample_weights=weights)
        b = train_head(*args, sample_weights=weights)
        self.assertEqual(a[3], b[3])
        for bad in [torch.ones(9), torch.zeros(6), torch.full((6,), float("nan"))]:
            with self.assertRaises(ValueError):
                train_head(*args, sample_weights=bad)
        for bad in [torch.ones(6, 3), torch.zeros(9, 3)]:
            with self.assertRaises(ValueError):
                train_head(*args, soft_targets=bad)
