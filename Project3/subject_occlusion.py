"""对验证集的猫图做等面积主体/背景遮挡，复用已经训练好的权重"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch
from PIL import Image, ImageDraw

from analysis import write_csv, write_json
from data_utils import dataset, loader
from models import Classifier


ROOT = Path(__file__).resolve().parent
SAMPLE_SEED = 71
SAMPLE_SIZE = 24
PATCH_SIZE = 4
GRID_SIZE = 32 // PATCH_SIZE
GROUPS = ("cat_to_dog", "cat_to_cat")
FILL_NAMES = ("gray", "image_mean")
METHODS = ("subject_minus_background", "ring_matched_difference")


def load_inputs(run, data_dir, device):
    selection = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    name = selection["final"]
    trained = json.loads((run / name / "result.json").read_text(encoding="utf-8"))
    model = Classifier(trained["residual"]).to(device)
    model.load_state_dict(torch.load(run / name / "best.pt", map_location=device, weights_only=True))
    model.eval()
    # 验证集来自官方训练批次，沿用正式训练时保存的验证索引
    with np.load(run / "split.npz") as split:
        val = split["val"]
        if len(val) != 5000 or np.intersect1d(val, split["train"]).size:
            raise ValueError("需要正式且与训练集无交集的 5,000 张验证图索引")
    return dataset(data_dir, train=True), val, model, name


def make_cards(data, samples, output, annotations=None):
    zoom = 5
    side = zoom * 32
    for start in range(0, len(samples), 12):
        panel = Image.new("RGB", (760, 624), "white")
        draw = ImageDraw.Draw(panel)
        for offset, sample in enumerate(samples[start:start + 12]):
            x = (offset % 4) * 190 + 18
            y = (offset // 4) * 208 + 35
            original = Image.fromarray(data.data[int(sample["index"])])
            panel.paste(original.resize((side, side), Image.Resampling.NEAREST), (x, y))
            card = sample["card"]
            draw.text((x + 47, y - 30), card, fill="black")
            for i in range(GRID_SIZE):
                pos = i * zoom * PATCH_SIZE
                draw.text((x + pos + 7, y - 14), chr(ord("A") + i), fill="black")
                draw.text((x - 13, y + pos + 6), str(i + 1), fill="black")
                if i:
                    for gap in range(0, side, 5):
                        draw.point((x + pos, y + gap), fill="white")
                        draw.point((x + gap, y + pos), fill="white")
            if annotations is not None:
                annotation = annotations[card]
                if annotation["exclude"]:
                    draw.text((x + 72, y - 30), "excluded", fill="black")
                for region, color in (("subject", "#ffb000"), ("background", "#43dcff")):
                    for tile in parse_tiles(annotation[region]):
                        row, col = location(tile)
                        left, top = x + col * zoom, y + row * zoom
                        size = PATCH_SIZE * zoom - 2
                        draw.rectangle((left, top, left + size, top + size), outline=color, width=2)
        prefix = "annotated" if annotations is not None else "cards"
        panel.save(output / f"{prefix}_{start // 12 + 1:02}.png")


@torch.inference_mode()
def prepare(data, val, model, device, output):
    cat, dog = (data.class_to_idx[name] for name in ("cat", "dog"))
    # 先按真实标签筛出猫图，再根据模型预测分成误判组和正确组
    cat_ids = val[np.asarray(data.targets)[val] == cat]
    batches = loader(data, cat_ids, 128, False, SAMPLE_SEED, 0, device)
    predictions = np.concatenate([model(x.to(device)).argmax(1).cpu().numpy() for x, _ in batches])
    rng = np.random.default_rng(SAMPLE_SEED)
    chosen = []
    counts = {}
    for group, label in zip(GROUPS, (dog, cat)):
        candidates = cat_ids[predictions == label]
        counts[group] = len(candidates)
        if len(candidates) < SAMPLE_SIZE:
            raise ValueError(f"{group} 只有 {len(candidates)} 张，少于计划抽取的 {SAMPLE_SIZE} 张")
        chosen.extend({"index": int(idx), "group": group}
                      for idx in rng.choice(candidates, SAMPLE_SIZE, replace=False))
    # 打乱两组样本，标注图只显示卡片编号，避免预测结果影响区域选择
    samples = [dict(card=f"{i:02}", **chosen[position])
               for i, position in enumerate(rng.permutation(len(chosen)), start=1)]
    write_csv(output / "sample_manifest.csv", samples)
    write_json(output / "population.json", {"validation_cats": len(cat_ids), "eligible_groups": counts})
    make_cards(data, samples, output)
    print(f"Saved {len(samples)} cards with predictions hidden.")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def parse_tiles(text):
    tiles = text.split()
    if len(tiles) != len(set(tiles)) or any(
        len(tile) != 2 or tile[0] not in "ABCDEFGH" or tile[1] not in "12345678" for tile in tiles
    ):
        raise ValueError(f"重复或无效的格子编号：{text}")
    return tiles


def location(tile):
    return (int(tile[1]) - 1) * PATCH_SIZE, (ord(tile[0]) - ord("A")) * PATCH_SIZE


def ring(tile):
    row, col = location(tile)
    # 用格子中心在横纵方向上离图像中心的最大距离划分方形环带
    return max(abs(row + PATCH_SIZE / 2 - 16), abs(col + PATCH_SIZE / 2 - 16))


def comparison(subject, background):
    effect = float(np.mean(list(subject.values())) - np.mean(list(background.values())))
    # 只在主体和背景都有标注的环带内比较，再平均各环带的差值
    matching = set(map(ring, subject)) & set(map(ring, background))
    matched = [
        np.mean([v for tile, v in subject.items() if ring(tile) == band])
        - np.mean([v for tile, v in background.items() if ring(tile) == band])
        for band in sorted(matching)
    ]
    return effect, float(np.mean(matched)) if matched else None, len(matched)


def summarize(rows, output):
    rng = np.random.default_rng(199)
    result = []
    for group in GROUPS:
        for fill in FILL_NAMES:
            selected = [r for r in rows if r["group"] == group and r["fill"] == fill]
            for column in METHODS:
                values = np.array([r[column] for r in selected if r[column] is not None])
                if not values.size:
                    continue
                # 以图像为单位进行有放回抽样，保留同一张图内的配对关系
                bootstrap = rng.choice(values, (10000, values.size), replace=True).mean(axis=1)
                low, high = np.quantile(bootstrap, [0.025, 0.975])
                result.append(dict(group=group, fill=fill, method=column, images=len(values),
                                   mean=float(values.mean()), median=float(np.median(values)),
                                   positive=int((values > 0).sum()), ci_low=float(low), ci_high=float(high)))
    write_csv(output / "summary.csv", result)
    plot_summary(result, output)


def plot_summary(rows, output):
    installed_fonts = set(font_manager.get_font_names())
    family = next((name for name in (
        "SimSun", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
        "Source Han Sans SC", "PingFang SC", "WenQuanYi Zen Hei",
    ) if name in installed_fonts), None)
    if family is None:
        raise RuntimeError("绘制中文图需要安装宋体或 Noto Sans CJK SC 等中文字体")
    font = font_manager.FontProperties(family=family)

    group_labels = {"cat_to_dog": "猫误判为狗", "cat_to_cat": "猫正确判为猫"}
    fill_labels = {"gray": "中灰填充", "image_mean": "图像平均色填充"}
    method_labels = {"subject_minus_background": "全部标注格",
                     "ring_matched_difference": "同一环带内"}
    available = {(row["fill"], row["method"]) for row in rows}
    settings = [(fill, method) for fill in FILL_NAMES for method in METHODS
                if (fill, method) in available]
    positions = {setting: i for i, setting in enumerate(settings)}

    # 两组共用纵轴位置，即使一组没有可匹配的环带也能按行比较
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), sharex=True, sharey=True)
    for ax, group in zip(axes, GROUPS):
        for row in rows:
            if row["group"] != group:
                continue
            y = positions[row["fill"], row["method"]]
            ax.hlines(y, float(row["ci_low"]), float(row["ci_high"]), color="#275a88", linewidth=2)
            ax.scatter(float(row["mean"]), y, color="#275a88", s=28)
            ax.annotate(f"{row['images']} 张", (0.97, y), xycoords=("axes fraction", "data"),
                        xytext=(0, 4), textcoords="offset points",
                        ha="right", va="bottom", fontproperties=font, fontsize=9)
        ax.axvline(0, color="#777777", linewidth=1, linestyle="--")
        ax.set_title(group_labels[group], fontproperties=font, fontsize=13, pad=8)
        ax.margins(x=0.09)
    axes[0].set_yticks(range(len(settings)), [
        f"{fill_labels[fill]} / {method_labels[method]}" for fill, method in settings
    ], fontproperties=font, fontsize=10)
    axes[0].set_ylim(len(settings) - 0.65, -0.5)
    fig.suptitle("CIFAR-10 验证集猫图的等面积遮挡", fontproperties=font, fontsize=16, y=0.96)
    fig.text(0.5, 0.875, "圆点为均值，横线为按图像重抽样得到的 95% 置信区间",
             ha="center", va="top", fontproperties=font, fontsize=11)
    fig.supxlabel("狗减猫的分差变化量（主体遮挡减背景遮挡）",
                  fontproperties=font, fontsize=12, y=0.04)
    fig.subplots_adjust(left=0.23, right=0.985, bottom=0.17, top=0.77, wspace=0.07)
    fig.savefig(output / "subject_vs_background.png", dpi=240)
    plt.close(fig)


@torch.inference_mode()
def evaluate(data, val, model, checkpoint, device, output, annotations):
    cat, dog = (data.class_to_idx[name] for name in ("cat", "dog"))
    samples = read_rows(output / "sample_manifest.csv")
    labels = read_rows(annotations)
    by_card = {row["card"]: row for row in labels}
    if len(by_card) != len(labels) or set(by_card) != {row["card"] for row in samples}:
        raise ValueError("每张抽样图片都需要恰好一条标注记录")
    make_cards(data, samples, output, by_card)
    image_results, patch_results, excluded = [], [], []
    val_ids = set(val.tolist())
    for sample in samples:
        idx, card, group = int(sample["index"]), sample["card"], sample["group"]
        if idx not in val_ids or data.targets[idx] != cat:
            raise ValueError(f"{card} 不是验证集中的猫图")
        annotation = by_card[card]
        subject = parse_tiles(annotation["subject"])
        background = parse_tiles(annotation["background"])
        if set(subject) & set(background):
            raise ValueError(f"{card} 的主体和背景格子重叠")
        if annotation["exclude"].strip():
            excluded.append(dict(**sample, reason=annotation["exclude"]))
            continue
        if len(subject) < 2 or len(background) < 2:
            raise ValueError(f"{card} 的主体和背景至少各需两个明确的格子，或填写排除原因")
        x = data[idx][0].to(device)
        base = model(x.unsqueeze(0))[0]
        if base.argmax().item() != {"cat_to_dog": dog, "cat_to_cat": cat}[group]:
            raise ValueError(f"{card} 的预测与样本清单不一致")
        # 用遮挡前的狗与猫的分数差作基准，差值上升表示预测更偏向狗
        margin = (base[dog] - base[cat]).item()
        tiles = subject + background
        # 归一化后的 0 对应中灰，每份图像副本只遮挡一个 4×4 格子
        for name, value in (("gray", 0), ("image_mean", x.mean((1, 2), keepdim=True))):
            masked = x.repeat(len(tiles), 1, 1, 1)
            for k, tile in enumerate(tiles):
                row, col = location(tile)
                masked[k, :, row:row + PATCH_SIZE, col:col + PATCH_SIZE] = value
            logits = model(masked)
            differences = (logits[:, dog] - logits[:, cat] - margin).cpu().tolist()
            effects = dict(zip(tiles, differences))
            subject_effects = {tile: effects[tile] for tile in subject}
            background_effects = {tile: effects[tile] for tile in background}
            full, matched, bands = comparison(subject_effects, background_effects)
            for tile in tiles:
                patch_results.append(dict(**sample, fill=name, tile=tile, ring=ring(tile),
                                          region="subject" if tile in subject_effects else "background",
                                          margin_before=margin, margin_change=effects[tile]))
            # 先汇总同一张图的主体与背景效应，让每张图在组内权重相同
            image_results.append(dict(**sample, fill=name, margin_before=margin,
                                      subject_tiles=len(subject), background_tiles=len(background),
                                      subject_mean=float(np.mean(list(subject_effects.values()))),
                                      background_mean=float(np.mean(list(background_effects.values()))),
                                      subject_minus_background=full,
                                      ring_matched_difference=matched, matched_rings=bands))
    write_csv(output / "per_tile.csv", patch_results)
    write_csv(output / "per_image.csv", image_results)
    if excluded:
        write_csv(output / "excluded.csv", excluded)
    summarize(image_results, output)
    write_json(output / "experiment_config.json", {
        "checkpoint": checkpoint, "split": "stored_validation_only", "sample_seed": SAMPLE_SEED,
        "per_group_drawn": SAMPLE_SIZE, "patch_side_pixels": PATCH_SIZE,
        "fills": FILL_NAMES, "margin": "dog_logit_minus_cat_logit",
        "delta": "masked_margin_minus_original_margin", "annotation": annotations.name,
        "included": len(image_results) // len(FILL_NAMES), "excluded": len(excluded),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "evaluate", "plot"))
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/full/seed_42")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/subject_occlusion")
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    # 已有汇总表时可直接重画，无需读取权重或验证集
    if args.mode == "plot":
        plot_summary(read_rows(args.output / "summary.csv"), args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    device = torch.device(args.device)
    data, val, model, name = load_inputs(args.run, args.data, device)
    if args.mode == "prepare":
        prepare(data, val, model, device, args.output)
    else:
        annotations = args.annotations or args.output / "annotations.csv"
        evaluate(data, val, model, name, device, args.output, annotations)


if __name__ == "__main__":
    main()
