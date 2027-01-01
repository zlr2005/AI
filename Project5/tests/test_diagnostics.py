import unittest

import torch

from src.diagnostics import compare, forward, mismatch, same_text
from src.fusion import EarlyFusionHead
from src.gating import GatedHead


class DiagnosticsTest(unittest.TestCase):
    def test_pairing(self):
        groups = list("aabcdefg")
        pixels = list("abbcdefg")
        strata = [0]*4 + [1]*4
        # 前四项的 a,a 与 b,b 约束可能冲突，分别验证独立限制。
        for g, p in [(groups, list(range(8))), (list(range(8)), pixels)]:
            for seed in range(42, 52):
                order = mismatch(g, p, seed, strata)
                self.assertEqual(sorted(order), list(range(8)))
                for i, j in enumerate(order):
                    self.assertEqual(strata[i], strata[j])
                    self.assertNotEqual(g[i], g[j])
                    self.assertNotEqual(p[i], p[j])
        with self.assertRaises(ValueError):
            mismatch([1], [1], 42)

    def test_bypass(self):
        t, v, c = torch.randn(8, 4), torch.randn(8, 3), torch.randn(8, 3)
        for name in ("M3", "M5", "M6"):
            dims = dict(text_dim=4, image_dim=3)
            head = (EarlyFusionHead(torch.randn(8, 7), 5, .2, **dims) if name == "M3"
                    else GatedHead(torch.randn(8, 8), 5, .2, name=name, gate_dim=4, **dims))
            head.eval()
            def run(x, y, z, mask=None):
                return forward(head, name, x, y, z, mask)[0]
            base = run(t, v, c)
            for mask in ("text", "image"):
                changed = (t+1, v, -c) if mask == "text" else (t, -v, c)
                self.assertTrue(torch.equal(run(t, v, c, mask), run(*changed, mask)))
            self.assertTrue(torch.equal(base, run(t, v, c)))
            self.assertEqual(torch.equal(base, run(t, v, -c)), name != "M6")

    def test_net(self):
        p, n = "positive", "neutral"
        row, kinds = compare([p, p, n], [p, n, n], [p, p, p])
        self.assertEqual(kinds, ["both_right", "fixed", "broken"])
        self.assertEqual(row["accuracy_delta"], 0)
        self.assertNotEqual(row["macro_delta"], 0)

    def test_groups(self):
        result, ix = same_text("aabbbcc", "abcdef"+"f", "0101101",
                               {"M1": "0000000", "M6": "0100001"})
        self.assertEqual(ix, [[0, 1], [2, 3, 4]])
        self.assertEqual(result["pairs"], 3)
        self.assertEqual(result["means"]["M6"]["both"], .5)
        with self.assertRaises(ValueError):
            same_text("aa", "ab", "01", {"M1": "01"})
