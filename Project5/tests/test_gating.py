"""合成输入验证门控结构、无旁路和相似度对齐。"""

import unittest

import torch

from src.gating import GatedHead, MODELS, distribution, similarity


class GatingTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(12, 8, generator=torch.Generator().manual_seed(3))

    def model(self, name):
        torch.manual_seed(42)
        return GatedHead(self.x[:9], 8, 0.2, name=name, text_dim=4, image_dim=3, gate_dim=5).eval()

    def test_shared_initialization_and_rng(self):
        ref = self.model("M5-fixed")
        state = torch.get_rng_state()
        for name in MODELS:
            model = self.model(name)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            torch.testing.assert_close(model.project.state_dict(), ref.project.state_dict())
            torch.testing.assert_close(model.classify.state_dict(), ref.classify.state_dict())
            torch.testing.assert_close(model.mean, self.x[:9].mean(0))

    def test_half_and_global(self):
        fixed, shared = self.model("M5-fixed"), self.model("M5-global")
        self.assertFalse(fixed.bias.requires_grad)
        self.assertTrue(shared.bias.requires_grad)
        h, g = fixed.components(self.x)
        pair = fixed.project(((self.x - fixed.mean) / fixed.scale)[:, :-1])
        t, v = pair.chunk(2, dim=1)
        torch.testing.assert_close(h, (t + v) / 2)
        torch.testing.assert_close(g, torch.full_like(g, 0.5))
        torch.testing.assert_close(fixed(self.x), shared(self.x))
        with torch.no_grad():
            shared.bias.fill_(1)
        self.assertEqual(shared.components(self.x)[1].unique().numel(), 1)

    def test_no_score_bypass(self):
        changed = self.x.clone()
        changed[:, -1] += 1
        for name in ("M5-fixed", "M5-global", "M5", "M6-const"):
            model = self.model(name)
            torch.testing.assert_close(model(self.x), model(changed), rtol=0, atol=0)

    def test_constant_uses_training_mean(self):
        const, real = self.model("M6-const"), self.model("M6")
        torch.testing.assert_close(const.state_dict(), real.state_dict())
        modified = self.x.clone()
        modified[:, -1] = real.mean[-1]
        torch.testing.assert_close(const(self.x), real(modified))

    def test_dynamic_score_gradient_and_width(self):
        for name, width in (("M6", 1), ("M7", 8)):
            x = self.x.clone().requires_grad_()
            model = self.model(name)
            h, g = model.components(x)
            self.assertEqual(g.shape, (12, width))
            self.assertTrue(((g > 0) & (g < 1)).all())
            self.assertGreater(torch.autograd.grad(g.sum(), x)[0][:, -1].abs().sum().item(), 0)
            self.assertEqual(h.shape, (12, 8))

    def test_cosine_and_alignment(self):
        a = torch.eye(2)
        ids = ["a", "b"]
        torch.testing.assert_close(similarity(a, -2*a, ids, ids), -torch.ones(2, 1))
        torch.testing.assert_close(similarity(a, a.flip(0), ids, ids), torch.zeros(2, 1))
        for other, order in [(a, ids[::-1]), (a[:1], ids), (a*0, ids), (a*float("nan"), ids)]:
            with self.assertRaises(ValueError):
                similarity(a, other, ids, order)

    def test_distribution(self):
        d = distribution(torch.tensor([0., 1.]))
        self.assertEqual((d["mean"], d["median"], d["std"]), (0.5, 0.5, 0.5))
