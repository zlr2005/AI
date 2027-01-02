import unittest
import torch
from src.attention import LocalHead, pool


class LocalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = torch.randn(4, 3+5*8)
        self.x[:, :3] = torch.tensor([1, 1, 0])

    def head(self, direction):
        torch.manual_seed(42)
        return LocalHead(self.x, 12, .2, direction=direction, limit=3, width=8,
                         heads=2, channels=8, patches=2).eval()

    def test_masked_pool(self):
        x = torch.tensor([[[1.], [3.], [50.]]])
        self.assertEqual(pool(x, torch.tensor([[1, 1, 0]])).item(), 2)

    def test_padding_and_locality(self):
        for mode in ("pool", "one", "both"):
            model = self.head(mode)
            other = self.x.clone()
            other[:, 19:27] += 100
            torch.testing.assert_close(model(self.x), model(other))
            other[:, -8:] *= -1
            self.assertFalse(torch.allclose(model(self.x), model(other)))
            self.assertEqual(model(self.x).shape, (4, 3))

    def test_shared_initialization_and_gradients(self):
        base = self.head("pool")
        for mode in ("one", "both"):
            model = self.head(mode)
            for k, v in base.state_dict().items():
                torch.testing.assert_close(v, model.state_dict()[k])
            model(self.x).square().mean().backward()
            for p in model.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(model.tv.in_proj_weight.grad.abs().sum(), 0)
            if mode == "both":
                self.assertGreater(model.vt.in_proj_weight.grad.abs().sum(), 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.head("unknown")
        with self.assertRaises(ValueError):
            LocalHead(self.x, 4, 0, direction="one", limit=3, width=8, heads=2)
