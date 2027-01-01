"""阶段 08。加权位置、投影、分类器和标准化在各组保持一致。"""

import torch
from torch import nn
from torch.nn import functional as F

from src.baselines import StandardizedHead, classifier
from src.fusion import ProjectAndConcat


MODELS = ("M5-fixed", "M5-global", "M5", "M6-const", "M6", "M7")
USES_SCORE = ("M6", "M7")


def similarity(text, image, text_ids, image_ids):
    if (list(text_ids) != list(image_ids) or len(set(text_ids)) != len(text_ids)
            or text.ndim != 2 or text.shape != image.shape or len(text) != len(text_ids)):
        raise ValueError("CLIP 图文维度或编号不匹配")
    for x in (text, image):
        if not torch.isfinite(x).all() or (x.norm(dim=1) < 1e-8).any():
            raise ValueError("CLIP 特征非法")
    return F.cosine_similarity(text, image, dim=1, eps=1e-8).unsqueeze(1)


class GatedHead(StandardizedHead):
    def __init__(self, train_features, hidden_dim, dropout, *, name, text_dim, image_dim, gate_dim):
        if name not in MODELS or train_features.size(1) != text_dim + image_dim + 1:
            raise ValueError("门控配置或输入维度不匹配")
        super().__init__(train_features)
        self.name = name
        self.project = ProjectAndConcat(text_dim, image_dim, hidden_dim)
        self.classify = classifier(hidden_dim, hidden_dim, dropout)
        # 隔离门控初始化对后续 Dropout 随机序列的影响。
        with torch.random.fork_rng(devices=[]):
            if name == "M5-fixed":
                self.register_buffer("bias", torch.zeros(1))
            elif name == "M5-global":
                self.bias = nn.Parameter(torch.zeros(1))
            else:
                width = 2 * hidden_dim + int(name != "M5")
                self.gate = nn.Sequential(nn.Linear(width, gate_dim), nn.GELU(),
                                          nn.Linear(gate_dim, hidden_dim if name == "M7" else 1))

    def components(self, x):
        x = (x - self.mean) / self.scale
        pair = self.project(x[:, :-1])
        t, v = pair.chunk(2, dim=1)
        if self.name in ("M5-fixed", "M5-global"):
            g = self.bias.sigmoid().expand(len(x), 1)
        else:
            if self.name != "M5":
                # 标准化后，训练相似度均值恰好对应 0。
                score = x[:, -1:] if self.name in USES_SCORE else torch.zeros_like(x[:, -1:])
                pair = torch.cat((pair, score), dim=1)
            g = self.gate(pair).sigmoid()
        return g * t + (1 - g) * v, g

    def forward(self, x):
        return self.classify(self.components(x)[0])


def distribution(values):
    x = values.detach().cpu().flatten().double()
    q = x.quantile(torch.tensor([0.05, 0.5, 0.95], dtype=x.dtype))
    return {"n": len(x), "mean": x.mean().item(), "std": x.std(unbiased=False).item(),
            "p05": q[0].item(), "median": q[1].item(), "p95": q[2].item()}
