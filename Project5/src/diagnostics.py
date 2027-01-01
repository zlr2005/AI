"""固定开发集的配对、反事实推理和组等权统计。"""
from collections import Counter, defaultdict
from itertools import combinations
from random import Random
from statistics import mean

import torch
from torch.nn.functional import cosine_similarity

from src.metrics import evaluate


def compare(y, base, pred):
    kinds = [("both_wrong", "fixed", "broken", "both_right")[2*int(a == z)+int(b == z)]
             for z, a, b in zip(y, base, pred, strict=True)]
    counts = Counter(kinds)
    before, after = evaluate(y, base), evaluate(y, pred)
    delta = after["accuracy"] - before["accuracy"]
    if abs(delta - (counts["fixed"] - counts["broken"]) / len(y)) > 1e-12:
        raise ValueError("净纠错率异常")
    return {**{k: counts[k] for k in ("both_right", "fixed", "broken", "both_wrong")},
            "accuracy_delta": delta, "macro_delta": after["macro_f1"] - before["macro_f1"]}, kinds


def mismatch(groups, pixels, seed, strata=None):
    """对随机排列整轮拒绝采样，保留一一映射。找不到全覆盖解时停止，禁止静默删行。"""
    rng = Random(seed)
    pools = defaultdict(list)
    for i, key in enumerate(strata if strata is not None else [None]*len(groups)):
        pools[key].append(i)
    perm = list(range(len(groups)))
    for pool in pools.values():
        shuffled = pool.copy()
        for _ in range(10000):
            rng.shuffle(shuffled)
            if all(groups[i] != groups[j] and pixels[i] != pixels[j] for i, j in zip(pool, shuffled)):
                for i, j in zip(pool, shuffled):
                    perm[i] = j
                break
        else:
            raise ValueError("无法全覆盖错配，需为各条件重新确定共同样本")
    return perm


def forward(head, name, t, v, c, mask=None, override=None):
    if name in ("M1", "M2"):
        return head(t if name == "M1" else v), None
    x = torch.cat((t, v), 1)
    if name != "M3":
        s = cosine_similarity(c, v).unsqueeze(1) if override is None else override
        if mask:
            s = head.mean[-1].expand(len(t), 1)
        x = torch.cat((x, s), 1)
    if not mask:
        return head(x), None if name == "M3" else head.components(x)[1].flatten()
    if mask not in ("text", "image"):
        raise ValueError(mask)
    project = head.net[0] if name == "M3" else head.project
    # 在 LayerNorm 后清零，门控和分类器都只能看到保留的模态。
    hook = getattr(project, mask).register_forward_hook(lambda module, inputs, out: torch.zeros_like(out))
    try:
        return head(x), None
    finally:
        hook.remove()


def same_text(texts, pixels, y, predictions):
    groups = defaultdict(list)
    for i, text in enumerate(texts):
        groups[text].append(i)
    rows, indices = [], []
    for group in groups.values():
        pairs = [(i, j) for i, j in combinations(group, 2) if y[i] != y[j] and pixels[i] != pixels[j]]
        if not pairs:
            continue
        if len({predictions["M1"][i] for i in group}) != 1:
            raise ValueError("相同输入的纯文本预测不同")
        row = {"n": len(group), "pairs": len(pairs)}
        for name, p in predictions.items():
            row[name] = {"accuracy": mean(p[i] == y[i] for i in group),
                         "both": mean(p[i] == y[i] and p[j] == y[j] for i, j in pairs)}
        rows.append(row)
        indices.append(group)
    return {"groups": len(rows), "n": sum(r["n"] for r in rows), "pairs": sum(r["pairs"] for r in rows),
            "rows": rows, "means": {name: {k: mean(r[name][k] for r in rows)
            for k in ("accuracy", "both")} for name in predictions} if rows else {}}, indices

def gate_chart(report):
    """可直接在 GitHub 查看，仅绘制聚合值。"""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 610">',
             '<rect width="920" height="610" fill="#f8fafc"/>',
             '<g font-family="Microsoft YaHei,Arial,sans-serif" fill="#17324b">']

    def label(x, y, text, size=15):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}">{text}</text>')

    def bar(x, y, w, h, color):
        parts.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')

    label(28, 40, "文本门控权重 g  ·  开发集分布与分组均值", 23)
    models = [("M5", "#355693"), ("M6", "#008476")]
    for j, (name, color) in enumerate(models):
        bar(700+90*j, 25, 15, 15, color)
        label(722+90*j, 39, name)
    label(28, 82, "各区间样本数", 17)
    label(500, 82, "分组", 17)
    label(611, 82, "样本数")
    label(710, 82, "均值  M5 / M6")
    for i in range(10):
        x = 32+44*i
        label(x, 395, f"{i/10:.1f}", 13)
        for j, (name, color) in enumerate(models):
            count = report[name]["bins"][i]
            h = 250*count/max(max(report[k]["bins"]) for k, _ in models)
            bar(x+18*j, 370-h, 16, h, color)
            label(x+18*j, 364-h, count, 10)
    label(466, 395, "1.0", 13)
    label(28, 444, "g 越大，融合时的文本权重越高。")
    label(28, 474, "区间宽 0.1，最后一档含 1。")
    label(28, 504, "相似度分界取训练集三分位点。")
    label(28, 534, "一致与分歧按 M1 和 M2 的预测划分。")
    label(28, 564, "门控权重本身不能衡量配图带来的准确率变化。")
    keys = "0-3 4-10 11+ topic no_topic positive neutral negative low mid high agree disagree".split()
    titles = "0–3词 4–10词 ≥11词 含话题 无话题 正向 中性 负向 低相似度 中相似度 高相似度 预测一致 预测分歧".split()
    for i, (key, title) in enumerate(zip(keys, titles)):
        y = 119+36*i
        label(500, y, title)
        if key not in report["M6"]["groups"]:
            label(620, y, 0)
            continue
        label(620, y, report["M6"]["groups"][key]["n"])
        for j, (name, color) in enumerate(models):
            g = report[name]["groups"][key]["gate"]
            bar(667, y-14+j*11, 190*g, 9, color)
            label(795+j*54, y, f"{g:.3f}", 14)
    return "\n".join(parts + ["</g>", "</svg>"]) + "\n"
