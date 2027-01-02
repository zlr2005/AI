import unittest

import torch

from src.iteration import ImageDropHead, paired
from src.metrics import evaluate


class IterationTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(32, 8)

    def make(self, p):
        return ImageDropHead(self.x, 5, 0, text_dim=4, image_dim=3, gate_dim=4,
                             probability=p, mask_seed=1042)

    def test_mask_stops_image_and_score(self):
        model = self.make(1)
        x = self.x.clone().requires_grad_()
        other = x.detach().clone()
        other[:, 4:] += 9
        a, g = model.components(x)
        b, h = model.components(other)
        self.assertTrue(torch.equal(a, b) and torch.equal(g, h))
        a.sum().backward()
        self.assertEqual(x.grad[:, 4:].abs().sum().item(), 0)
        self.assertGreater(x.grad[:, :4].abs().sum().item(), 0)
        self.assertEqual(model.masked, 64)

    def test_eval_has_full_input(self):
        a, b = self.make(1), self.make(0)
        b.load_state_dict(a.state_dict())
        a.eval()
        self.assertTrue(torch.equal(a(self.x), b(self.x)))
        self.assertEqual(a.seen, 0)
        with self.assertRaises(ValueError):
            self.make(1.01)

    def test_separate_random_stream(self):
        a, b = self.make(.5), self.make(.5)
        b.load_state_dict(a.state_dict())
        state = torch.get_rng_state()
        for _ in range(3):
            self.assertTrue(torch.equal(a(self.x), b(self.x)))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(0 < a.masked < a.seen == 96)

    def test_paired_criteria(self):
        p, n = "positive", "negative"
        y = [p, n, n]
        old = [n, n, n]
        rows = [dict(guid=str(i), truth=z, pred=dict(M1=z, M2=p, M6=a))
                for i, (z, a) in enumerate(zip(y, old))]
        rows[0]["pred"]["M2"] = n
        rows[2]["pred"]["M2"] = n
        cfg = dict(dev_n=3, target_n=2, broken_below=1, net_above=-1,
                   macro_floor=evaluate(y, old)["macro_f1"])
        report, cases = paired(rows, old, y, cfg)
        self.assertTrue(report["retain"])
        self.assertEqual(cases[0]["change"], "fixed")
        self.assertFalse(paired(rows, old, old, cfg)[0]["retain"])
        with self.assertRaises(ValueError):
            paired(rows, y, y, cfg)
        with self.assertRaises(ValueError):
            paired(rows, old, y, {**cfg, "target_n": 3})
