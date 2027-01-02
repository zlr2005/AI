"""阶段 10。训练时独立抽取缺图样本，验证时保留完整配对。"""
import torch

from src.gating import GatedHead
from src.diagnostics import compare
from src.metrics import evaluate


class ImageDropHead(GatedHead):
    def __init__(self, *args, probability, mask_seed, **kwargs):
        super().__init__(*args, name="M6", **kwargs)
        if not 0 <= probability <= 1:
            raise ValueError("遮蔽概率越界")
        self.probability = probability
        self.rng = torch.Generator().manual_seed(mask_seed)
        self.seen = self.masked = 0

    def components(self, x):
        if not self.training or not self.probability:
            return super().components(x)
        missing = torch.rand((len(x), 1), generator=self.rng) < self.probability
        self.seen += len(x)
        self.masked += int(missing.sum())
        missing = missing.to(x.device)
        z = (x - self.mean) / self.scale
        t, v = self.project(z[:, :-1]).chunk(2, dim=1)
        v = v.masked_fill(missing, 0)
        # 训练均值标准化后为零。门控和分类器均无图像旁路。
        s = z[:, -1:].masked_fill(missing, 0)
        g = self.gate(torch.cat((t, v, s), 1)).sigmoid()
        return g*t + (1-g)*v, g


def paired(rows, before, after, config):
    truth = [r["truth"] for r in rows]
    text = [r["pred"]["M1"] for r in rows]
    target = [a != r["pred"]["M2"] for a, r in zip(text, rows)]
    if (len(rows) != config["dev_n"] or sum(target) != config["target_n"]
            or before != [r["pred"]["M6"] for r in rows] or len(after) != len(rows)):
        raise ValueError("未复现阶段 09 的样本或 M6 预测")
    report = {}
    for key, ix in (("all", range(len(rows))), ("disagree", [i for i, flag in enumerate(target) if flag]),
                    ("agree", [i for i, flag in enumerate(target) if not flag])):
        y, m1, a, b = ([seq[i] for i in ix] for seq in (truth, text, before, after))
        report[key] = {"before": evaluate(y, a), "after": evaluate(y, b),
                       "before_vs_M1": compare(y, m1, a)[0], "after_vs_M1": compare(y, m1, b)[0],
                       "change": compare(y, a, b)[0]}
    old = report["disagree"]["before_vs_M1"]
    if (old["broken"] != config["broken_below"] or old["fixed"]-old["broken"] != config["net_above"]
            or report["all"]["before"]["macro_f1"] != config["macro_floor"]):
        raise ValueError("基线偏离预先锁定的验收值")
    new = report["disagree"]["after_vs_M1"]
    report["checks"] = {"fewer_broken": new["broken"] < config["broken_below"],
                        "more_net": new["fixed"]-new["broken"] > config["net_above"],
                        "macro_floor": report["all"]["after"]["macro_f1"] >= config["macro_floor"]}
    report["retain"] = all(report["checks"].values())
    changes = compare(truth, before, after)[1]
    return report, [dict(guid=r["guid"], truth=r["truth"], target=flag, before=a, after=b,
                         change=k, M1=r["pred"]["M1"], M2=r["pred"]["M2"])
                    for r, flag, a, b, k in zip(rows, target, before, after, changes, strict=True)]
