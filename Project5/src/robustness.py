"""训练集类别权重、精确冲突组和标签噪声对照。"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import nn
from torch.nn import functional as F

from src.data import LABELS, inspect_sample
from src.metrics import LABEL_TO_ID


class FocalLoss(nn.Module):
    def __init__(self, gamma):
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma 不能为负")
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        return ((-torch.expm1(-ce)).pow(self.gamma) * ce).mean()


def inverse_weights(labels):
    """N/(K*n_c)，返回按类别和按训练行排列的两种权重。"""
    counts = Counter(labels)
    if set(counts) != set(LABELS):
        raise ValueError("训练集必须包含三类有效标签")
    weights = torch.tensor([len(labels) / (len(LABELS) * counts[y]) for y in LABELS])
    return weights, weights[[LABEL_TO_ID[y] for y in labels]]


def conflict_groups(labels, fingerprints):
    members = defaultdict(list)
    for i, (label, fp) in enumerate(zip(labels, fingerprints, strict=True)):
        if label not in LABELS:
            raise ValueError("冲突检查只接受有标签样本")
        members[fp.text, fp.pixels].append(i)
    return [rows for rows in members.values() if len({labels[i] for i in rows}) > 1]


def inspect_conflicts(samples):
    # 每次只传入一个集合，按原始解码文本与校正后的 RGB 匹配。
    with ThreadPoolExecutor(max_workers=4) as pool:
        return conflict_groups([s.tag for s in samples],
                               (item[2] for item in pool.map(inspect_sample, samples)))


def unaffected(n, groups):
    removed = {i for rows in groups for i in rows}
    return [i for i in range(n) if i not in removed]


def frequency_targets(labels, groups):
    hard = torch.tensor([LABEL_TO_ID[y] for y in labels])
    soft = F.one_hot(hard, len(LABELS)).float()
    for rows in groups:
        soft[rows] = soft[rows].mean(0)
    return soft


def equivalence_check(labels, groups):
    """整组共享一组 logits，检查按成员平均的损失及对共享 logits 的梯度。"""
    if not groups:
        return None
    delta_loss = delta_grad = 0.0
    for rows in groups:
        y = torch.tensor([LABEL_TO_ID[labels[i]] for i in rows])
        z = torch.tensor([0.7, -0.2, 1.1], dtype=torch.float64, requires_grad=True)
        logits = z.expand(len(rows), -1)
        freq = F.one_hot(y, len(LABELS)).double().mean(0)
        a = F.cross_entropy(logits, y)
        b = F.cross_entropy(logits, freq.expand_as(logits))
        ga, = torch.autograd.grad(a, z)
        gb, = torch.autograd.grad(b, z)
        delta_loss = max(delta_loss, abs(a.item() - b.item()))
        delta_grad = max(delta_grad, (ga - gb).abs().max().item())
    if max(delta_loss, delta_grad) > 1e-12:
        raise ValueError("共享 logits 下的整组交叉熵不一致")
    return {"max_loss_error": delta_loss, "max_gradient_error": delta_grad}
