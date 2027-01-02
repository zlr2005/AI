import unittest
import torch

from src.auxiliary import AuxiliaryHead, selective_flip, subsets, with_presence
from src.preprocessing import epoch_selector


class AuxiliaryTest(unittest.TestCase):
    def test_missing(self):
        result = with_presence(torch.ones(3, 2), ["word", "", "   "])
        self.assertEqual(result.tolist(), [[1, 1, 1], [0, 0, 0], [0, 0, 0]])
        with self.assertRaises(ValueError):
            with_presence(torch.ones(3, 2), ["one"])

    def test_disabled_channels(self):
        x = torch.randn(12, 12)
        for enabled in [(1,0,0,0), (1,1,0,0), (1,1,1,0), (1,1,0,1), (1,0,1,0)]:
            model = AuxiliaryHead(x, 8, .2, widths=[3]*4, enabled=enabled).eval()
            altered = x.clone()
            for i, on in enumerate(enabled):
                if not on:
                    altered[:, 3*i:3*i+3] = torch.randn(12, 3)
            self.assertTrue(torch.equal(model(x), model(altered)))

    def test_both_channels_receive_gradients(self):
        x = torch.randn(12, 12)
        model = AuxiliaryHead(x, 8, 0, widths=[3]*4, enabled=[1]*4)
        model(x).square().mean().backward()
        for layer in model.projects:
            self.assertGreater(layer[0].weight.grad.abs().sum().item(), 0)

    def test_selective(self):
        views = torch.ones(40, 1, 2)
        x = torch.zeros(40, 6)
        flags = [True, False]*20
        a = selective_flip(views, 42, .5, flags)
        b = epoch_selector(views, 42, .5)
        for epoch in (1, 2, 5):
            out = a(epoch, x)
            self.assertTrue(torch.equal(out[1::2], b(epoch, x)[1::2]))
            self.assertEqual(out[::2].sum(), 0)
            self.assertEqual(out[:, :-2].sum(), 0)
        self.assertEqual(x.sum(), 0)

    def test_groups(self):
        labels = ["positive", "negative", "neutral"]
        d = subsets(labels, labels, [True, False, False])
        self.assertEqual(d["detected"]["n"], 1)
        self.assertEqual(d["empty"]["n"], 2)
        self.assertIsNone(subsets(labels, labels, [False]*3)["detected"])
        with self.assertRaises(ValueError):
            subsets(labels, labels, [True])
