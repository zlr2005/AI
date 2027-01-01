"""多数类、单模态分类头及单模态与融合实验共用的训练循环。"""

from collections import Counter
from copy import deepcopy
from time import perf_counter

import torch
from torch import nn

from src.data import LABELS
from src.metrics import LABEL_TO_ID, evaluate


def majority_label(train_labels):
    if not train_labels or not set(train_labels) <= set(LABELS):
        raise ValueError("多数类需要有效训练标签")
    counts = Counter(train_labels)
    return max(LABELS, key=counts.__getitem__)


def classifier(input_dim, hidden_dim, dropout):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden_dim, len(LABELS)),
    )


class StandardizedHead(nn.Module):
    def __init__(self, train_features):
        super().__init__()
        # 只拟合训练特征，均值和标准差随最佳权重一起保存。
        self.register_buffer("mean", train_features.mean(0))
        self.register_buffer("scale", train_features.std(0, unbiased=False).clamp_min(1e-6))

    def forward(self, x):
        return self.net((x - self.mean) / self.scale)


class Head(StandardizedHead):
    def __init__(self, train_features, hidden_dim, dropout):
        super().__init__(train_features)
        self.net = classifier(train_features.shape[1], hidden_dim, dropout)


def train_head(features, train_labels, dev_labels, config, device, *, head_factory=Head,
               epoch_features=None, loss_fn=None, soft_targets=None, sample_weights=None):
    """输入按 train、dev 顺序拼接。以开发集 Macro-F1 选最早达到最佳值的轮次。"""
    n = len(train_labels)
    if not n or not dev_labels or len(features) != n + len(dev_labels):
        raise ValueError("训练与验证特征行数错误")
    start = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(config["seed"])
    order = torch.Generator().manual_seed(config["seed"])
    train_x = features[:n].to(device)
    dev_x = features[n:].to(device)
    train_y = torch.tensor([LABEL_TO_ID[y] for y in train_labels], device=device)
    if soft_targets is not None:
        if (soft_targets.shape != (n, len(LABELS)) or not soft_targets.is_floating_point()
                or (soft_targets < 0).any()
                or not torch.allclose(soft_targets.sum(1), torch.ones_like(soft_targets[:, 0]))):
            raise ValueError("训练软标签必须为逐行归一化的三类概率")
        train_y = soft_targets.to(device=device, dtype=train_x.dtype)
    if sample_weights is not None:
        if (sample_weights.shape != (n,) or not torch.isfinite(sample_weights).all()
                or (sample_weights <= 0).any()):
            raise ValueError("训练抽样权重必须逐条为正")
        sample_weights = sample_weights.cpu().double()
    head = head_factory(train_x, config["hidden_dim"], config["dropout"]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    loss_fn = nn.CrossEntropyLoss() if loss_fn is None else loss_fn.to(device)
    best, best_epoch, best_state = -1.0, 0, None
    history = []
    for epoch in range(1, config["max_epochs"] + 1):
        head.train()
        # 始终用原始训练视图拟合标准化统计量。回调只能替换训练输入。
        epoch_x = train_x if epoch_features is None else epoch_features(epoch, train_x)
        if epoch_x.shape != train_x.shape:
            raise ValueError("增强不能改变每轮训练的行数或特征维度")
        total = torch.zeros((), device=device)
        if sample_weights is None:
            shuffled = torch.randperm(n, generator=order).to(device)
        else:
            shuffled = torch.multinomial(sample_weights, n, replacement=True, generator=order).to(device)
        for idx in shuffled.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(head(epoch_x[idx]), train_y[idx])
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        if not torch.isfinite(total):
            raise ValueError("训练出现非有限损失")
        head.eval()
        with torch.no_grad():
            pred = head(dev_x).argmax(1).tolist()
        scores = evaluate(dev_labels, [LABELS[i] for i in pred])
        history.append({"epoch": epoch, "train_loss": total.item() / n,
                        "accuracy": scores["accuracy"], "macro_f1": scores["macro_f1"]})
        if scores["macro_f1"] > best:
            best, best_epoch = scores["macro_f1"], epoch
            best_state = deepcopy(head.state_dict())
        if epoch - best_epoch >= config["patience"]:
            break
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        probs = head(dev_x).softmax(1).cpu()
    if not torch.isfinite(probs).all():
        raise ValueError("预测概率非法")
    stats = {"best_epoch": best_epoch, "epochs": len(history),
             "trainable_params": sum(p.numel() for p in head.parameters()),
             "train_seconds": round(perf_counter() - start, 3),
             "train_peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2)
             if device.type == "cuda" else None}
    return head.cpu().state_dict(), probs, stats, history
