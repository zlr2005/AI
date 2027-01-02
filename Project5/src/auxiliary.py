"""独立的图像衍生通道与仅训练阶段的选择性翻转。"""
import torch
from torch import nn

from src.baselines import StandardizedHead, classifier
from src.preprocessing import epoch_selector
from src.metrics import evaluate


class AuxiliaryHead(StandardizedHead):
    """四个固定位置。关闭的分支在投影后清零，分类器输入宽度不变。"""
    def __init__(self, features, hidden, dropout, *, widths, enabled):
        if len(widths) != 4 or len(enabled) != 4 or sum(widths) != features.size(1):
            raise ValueError("通道维度或开关错误")
        super().__init__(features)
        self.widths, self.enabled = widths, enabled
        self.projects = nn.ModuleList(nn.Sequential(nn.Linear(w, hidden), nn.LayerNorm(hidden))
                                      for w in widths)
        self.classify = classifier(4*hidden, hidden, dropout)

    def forward(self, x):
        parts = ((x-self.mean)/self.scale).split(self.widths, 1)
        projected = [layer(p) if on else p.new_zeros(len(x), layer[0].out_features)
                     for layer, p, on in zip(self.projects, parts, self.enabled)]
        return self.classify(torch.cat(projected, 1))


def with_presence(x, strings):
    if len(x) != len(strings):
        raise ValueError("辅助文本行数不一致")
    present = x.new_tensor([bool(s.strip()) for s in strings]).unsqueeze(1)
    return torch.cat((x * present, present), 1)


def selective_flip(views, seed, prob, has_text):
    if len(views) != len(has_text):
        raise ValueError("翻转标记行数错误")
    choose = epoch_selector(views, seed, prob)

    def select(epoch, base):
        result = choose(epoch, base)
        keep = torch.tensor(has_text, dtype=torch.bool, device=base.device)
        result[keep] = base[keep]
        return result
    return select


def subsets(y, pred, flags):
    if not len(y) == len(pred) == len(flags):
        raise ValueError("开发集行数不一致")
    scores = {}
    for name, flag in (("detected", True), ("empty", False)):
        indices = [i for i, v in enumerate(flags) if v == flag]
        scores[name] = evaluate([y[i] for i in indices], [pred[i] for i in indices]) if indices else None
    return scores
