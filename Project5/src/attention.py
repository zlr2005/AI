"""同源 token 和 patch 上的池化、单向和双向交叉注意力。"""
import torch
from torch import nn
from src.baselines import classifier


def pool(x, valid):
    return (x * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


class LocalHead(nn.Module):
    def __init__(self, features, hidden, dropout, *, direction, limit, width, heads,
                 channels=768, patches=49):
        super().__init__()
        if direction not in ("pool", "one", "both"):
            raise ValueError(direction)
        self.limit, self.channels = limit, channels
        if features.size(1) != limit + (limit + patches)*channels:
            raise ValueError("局部特征维度错误")
        def project():
            return nn.Sequential(nn.Linear(channels, width), nn.LayerNorm(width))
        self.text, self.image = project(), project()
        self.classify = classifier(2*width, hidden, dropout)
        self.norm_t, self.norm_v = [nn.LayerNorm(width, elementwise_affine=False) for _ in range(2)]
        with torch.random.fork_rng(devices=[]):
            if direction != "pool":
                self.tv = nn.MultiheadAttention(width, heads, batch_first=True)
            if direction == "both":
                self.vt = nn.MultiheadAttention(width, heads, batch_first=True)

    def forward(self, x):
        valid = x[:, :self.limit].bool()
        seq = x[:, self.limit:].reshape(len(x), -1, self.channels)
        t, v = self.text(seq[:, :self.limit]), self.image(seq[:, self.limit:])
        a, b = t, v
        if hasattr(self, "tv"):
            a = t + self.tv(t, v, v, need_weights=False)[0]
        if hasattr(self, "vt"):
            b = v + self.vt(v, t, t, key_padding_mask=~valid, need_weights=False)[0]
        return self.classify(torch.cat((pool(self.norm_t(a), valid), self.norm_v(b).mean(1)), 1))
