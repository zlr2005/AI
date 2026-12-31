"""阶段 05。M3 按模态投影再拼接，M4 对齐两支概率，D1 仅重排冻结特征。"""

from collections import Counter

import torch
from torch import nn

from src.baselines import StandardizedHead, classifier
from src.data import LABELS


class ProjectAndConcat(nn.Module):
    """输入已按 train 统计量逐维标准化，列顺序固定为文本、图像。"""

    def __init__(self, text_dim, image_dim, hidden_dim):
        super().__init__()
        self.text = nn.Sequential(nn.Linear(text_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.image = nn.Sequential(nn.Linear(image_dim, hidden_dim), nn.LayerNorm(hidden_dim))

    def forward(self, x):
        t, v = x.split([self.text[0].in_features, self.image[0].in_features], dim=1)
        return torch.cat((self.text(t), self.image(v)), dim=1)


class EarlyFusionHead(StandardizedHead):
    def __init__(self, train_features, hidden_dim, dropout, *, text_dim, image_dim):
        if text_dim <= 0 or image_dim <= 0 or train_features.shape[1] != text_dim + image_dim:
            raise ValueError("图文特征维度不匹配")
        super().__init__(train_features)
        self.net = nn.Sequential(
            ProjectAndConcat(text_dim, image_dim, hidden_dim),
            classifier(2 * hidden_dim, hidden_dim, dropout),
        )


def control_order(main_train, main_dev, d1_train, d1_dev, labels):
    """两份清单必须是相同样本池的两个排列，D1 不改变类别配额。"""
    ids = main_train + main_dev
    control = d1_train + d1_dev
    positions = {g: i for i, g in enumerate(ids)}
    if (len(positions) != len(ids) or len(set(control)) != len(control)
            or set(control) != positions.keys()):
        raise ValueError("编号重复或 D1 样本范围与主划分不一致")
    for main, d1 in ((main_train, d1_train), (main_dev, d1_dev)):
        if not main or Counter(labels[g] for g in main) != Counter(labels[g] for g in d1):
            raise ValueError("D1 的类别配额与主划分不一致")
    return [positions[g] for g in control]


def late_fusion(text, image, alpha):
    """对同一批 dev 按同一类别顺序计算。两支均由本次训练直接返回。"""
    if not 0 <= alpha <= 1:
        raise ValueError("文本权重必须在 [0, 1] 之间")
    if text.shape != image.shape or text.ndim != 2 or not len(text) or text.size(1) != len(LABELS):
        raise ValueError("两支概率必须具有相同的 N×3 形状")
    for branch in (text, image):
        if (not branch.is_floating_point() or not torch.isfinite(branch).all()
                or (branch < 0).any() or (branch > 1).any()
                or not torch.allclose(branch.sum(1), torch.ones_like(branch[:, 0]))):
            raise ValueError("无效的三分类概率")
    return alpha * text + (1 - alpha) * image


def select_weight(candidates, tolerance):
    """只看主划分 dev。容差内优先准确率，再看宏 F1，完全同分按配置顺序。"""
    if not candidates or not 0 <= tolerance < 1:
        raise ValueError("无候选或 Macro-F1 容差非法")
    best = max(c["scores"]["macro_f1"] for c in candidates)
    close = [c for c in candidates if c["scores"]["macro_f1"] == best
             or best - c["scores"]["macro_f1"] < tolerance]
    winner = max(close, key=lambda c: (c["scores"]["accuracy"], c["scores"]["macro_f1"]))
    return winner["alpha"]
