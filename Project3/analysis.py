import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def curves(history, folder):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    epochs = [row["epoch"] for row in history]
    for axis, metric in zip(axes, ("loss", "accuracy")):
        for split in ("train", "val"):
            axis.plot(epochs, [r[f"{split}_{metric}"] for r in history], label=split)
        axis.set(xlabel="Epoch", ylabel=metric.capitalize())
        axis.legend()
    save_plot(fig, folder / "curves.png")


def schedule_comparison(out, reference, challenger):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for result in (reference, challenger):
        with (out / result["name"] / "history.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        for ax, key in zip(axes, ("lr", "val_accuracy")):
            ax.plot([int(r["epoch"]) for r in rows], [float(r[key]) for r in rows],
                    label=result["schedule"])
    for ax, label in zip(axes, ("Learning rate", "Validation accuracy")):
        ax.set(xlabel="Epoch", ylabel=label)
        ax.legend()
    save_plot(fig, out / "learning_rate_comparison.png")


def evaluate(model, batches, data, indices, device, out, seed):
    model.eval()
    predictions, confidences = [], []
    # softmax 最大值作为预测置信度，其所在位置作为预测类别
    with torch.no_grad():
        for x, _ in batches:
            confidence, pred = model(x.to(device)).softmax(dim=1).max(dim=1)
            predictions.extend(pred.cpu().tolist())
            confidences.extend(confidence.cpu().tolist())
    y = np.asarray(data.targets)[indices]
    pred = np.asarray(predictions)
    names = data.classes
    # 将真实和预测类别编码为 0 到 99，统计后还原为十乘十混淆矩阵
    cm = np.bincount(10 * y + pred, minlength=100).reshape(10, 10)
    rows = [{"class": name, "correct": int(cm[k, k]), "total": int(cm[k].sum()),
             "accuracy": float(cm[k, k] / cm[k].sum())} for k, name in enumerate(names)]
    write_csv(out / "class_accuracy.csv", rows)
    write_csv(out / "predictions.csv", [
        dict(index=int(idx), truth=names[a], prediction=names[b], confidence=p)
        for idx, a, b, p in zip(indices, y, pred, confidences)])
    write_json(out / "metrics.json", dict(accuracy=float((y == pred).mean()),
               correct=int(cm.trace()), total=len(y), classes=names, confusion=cm.tolist()))
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm, cmap="Blues")
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=range(10), yticks=range(10), yticklabels=names,
           xlabel="Predicted class", ylabel="True class")
    ax.set_xticklabels(names, rotation=40, ha="right")
    save_plot(fig, out / "confusion.png")
    errors = cm.copy()
    # 排除对角线上的正确分类，选出数量最多的有向误分类进行解释
    np.fill_diagonal(errors, 0)
    if errors.max() > 0:
        a, b = np.unravel_index(errors.argmax(), errors.shape)
        explain(model, data, indices, y, pred, int(a), int(b), device, out, seed)


def explain(model, data, indices, y, pred, a, b, device, out, seed):
    # 固定抽样规则，比较同一真实类别中的典型误分和正确预测
    rng = np.random.default_rng(seed)
    records = []
    examples = []
    for group, label in (("error", b), ("correct", a)):
        candidates = indices[(y == a) & (pred == label)]
        selected = rng.choice(candidates, size=min(30, len(candidates)), replace=False)
        for n, idx in enumerate(selected):
            image, _ = data[int(idx)]
            x = image.unsqueeze(0).to(device)
            features = model.features(x)
            logits = model.classify(features)
            # 求预测类别得分对特征图的梯度，空间平均后得到各通道权重
            grad, = torch.autograd.grad(logits[0, label], features)
            cam = (grad.mean((2, 3), keepdim=True) * features).sum(1, keepdim=True).relu()
            # 将热图放大到原图尺寸，用于叠加显示和区域响应统计
            heat = F.interpolate(cam.detach(), (32, 32), mode="bilinear", align_corners=False)
            heat = heat[0, 0].cpu().numpy()
            # 对十六个互不重叠的等大区域打分，用同样的填充值检验预测变化
            scores = heat.reshape(4, 8, 4, 8).mean((1, 3)).flatten()
            high, low = int(scores.argmax()), int(scores.argmin())
            rand = int(rng.integers(16))
            masked = x.repeat(3, 1, 1, 1)
            for row, patch in enumerate([high, low, rand]):
                r, c = divmod(patch, 4)
                # 归一化后的零值对应原图中灰色，各副本仅遮挡一个等面积方块
                masked[row, :, 8*r:8*r+8, 8*c:8*c+8] = 0
            with torch.no_grad():
                base = logits[0, label].item()
                # 正值表示遮挡降低了模型对原预测类别的得分
                drops = (base - model(masked)[:, label]).cpu().tolist()
            records.append(dict(index=int(idx), group=group, truth=data.classes[a],
                                prediction=data.classes[label], high_patch=high, low_patch=low,
                                random_patch=rand, flat_cam=bool(np.ptp(scores) == 0),
                                high_drop=drops[0], low_drop=drops[1], random_drop=drops[2]))
            if n < 3:
                examples.append((image.permute(1, 2, 0).numpy() / 2 + 0.5, heat,
                                 f"{data.classes[a]} → {data.classes[label]}  #{idx}"))
    write_csv(out / "occlusion.csv", records)
    summary = []
    for group in ("error", "correct"):
        # 排除各块响应完全相同的热图，再汇总高低响应及随机遮挡的效果
        rows = [r for r in records if r["group"] == group and not r["flat_cam"]]
        if rows:
            summary.append(dict(group=group, count=len(rows), **{
                key: float(np.mean([r[key] for r in rows]))
                for key in ("high_drop", "low_drop", "random_drop")}))
    write_json(out / "occlusion_means.json", summary)
    fig, axes = plt.subplots(2, len(examples), squeeze=False, figsize=(2.5*len(examples), 5))
    for col, (img, heat, title) in enumerate(examples):
        for axis in axes[:, col]:
            axis.imshow(img)
            axis.axis("off")
        axes[0, col].set_title(title, fontsize=9)
        axes[1, col].imshow(heat, alpha=0.45, cmap="inferno")
    save_plot(fig, out / "grad_cam.png")
