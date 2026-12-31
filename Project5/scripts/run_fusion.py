"""阶段 05。离线重训 M1/M2，比较 M3/M4，并独立运行 D1 的 M1/M3。"""

import argparse
from collections import Counter
from datetime import datetime
from functools import partial
import json
from pathlib import Path
from time import perf_counter

# 复用阶段 04 入口设置的离线模式及确定性 CUDA 环境。
from scripts.run_baselines import (
    environment, fit_model, save_json, score_predictions, select_ids, setup_device, source_hash,
)
import torch

from scripts.download_models import CONFIG, model_dir
from src.data import DEFAULT_DATA, PROJECT, load_manifests
from src.features import features_for
from src.fusion import EarlyFusionHead, control_order, late_fusion, select_weight
from src.splits import LOCK_PATH, load_groups


FUSION_CONFIG = PROJECT / "configs/fusion.json"
EXTRA_FILES = ("scripts/run_fusion.py", "src/fusion.py", "configs/fusion.json")


def fit_split(folder, train, dev, labels, text, image, encoders, config, device, *, d1):
    """每次调用重新训练，在该划分内拟合标准化、早停和保存最优权重。"""
    folder.mkdir()
    train_y, dev_y = [labels[g] for g in train], [labels[g] for g in dev]
    save_json(folder / "dev.json", {"ids": dev, "labels": dev_y})
    text_params = encoders["text"]["encoder_params"]
    image_params = encoders["image"]["encoder_params"]
    early = partial(EarlyFusionHead, text_dim=config["text"]["dim"],
                    image_dim=config["image"]["dim"])
    models = {"M1": (text, text_params, {})}
    if not d1:
        models["M2"] = (image, image_params, {})
    models["M3"] = (torch.cat((text, image), dim=1), text_params + image_params,
                    {"head_factory": early})
    results, probabilities = {}, {}
    for model_id, (x, frozen, options) in models.items():
        probs, fitted = fit_model(model_id, x, train_y, dev, dev_y, config, device, folder, **options)
        fitted["total_params"] = frozen + fitted["head"]["trainable_params"]
        results[model_id] = fitted
        probabilities[model_id] = probs
    return results, probabilities


def evaluate_late(folder, dev, labels, models, probabilities, fusion):
    truth = {g: labels[g] for g in dev}
    weights = fusion["text_weights"]
    if 0.5 not in weights or len(set(weights)) != len(weights):
        raise ValueError("候选权重须包含等权且不能重复")
    candidates = []
    started = perf_counter()
    for alpha in weights:
        probs = late_fusion(probabilities["M1"], probabilities["M2"], alpha)
        scores = score_predictions(probs, dev, truth, folder / f"M4_alpha{alpha}_dev.json")
        candidates.append({"alpha": alpha, "scores": scores})
        print(f"M4 文本权重 {alpha}: Accuracy {scores['accuracy']:.2%}, "
              f"Macro-F1 {scores['macro_f1']:.2%}")
    selected = select_weight(candidates, fusion["macro_f1_tolerance"])
    print("M4 主划分 dev 选出的文本权重", selected)
    return {
        "equal_alpha": 0.5, "selected_alpha": selected, "candidates": candidates,
        "selection": "dev macro_f1 within tolerance, then accuracy, macro_f1, grid order",
        "total_params": sum(models[k]["total_params"] for k in ("M1", "M2")),
        "additional_trainable_params": 0,
        "cpu_eval_and_save_seconds": round(perf_counter() - started, 4),
    }


def overlap_scores(train_groups, dev_groups, labels, predictions, expected):
    """按 D1 的开发样本是否与 D1 训练样本同组分层，沿用整体验证选出的权重。"""
    known = set(train_groups.values())
    dev = list(dev_groups)
    matched = [group in known for group in dev_groups.values()]
    if len(dev) != expected["dev"] or sum(matched) != expected["group"]:
        raise ValueError("D1 跨集同组数量与锁定摘要不符")
    result = {}
    for subset, repeated in (("overlap", True), ("other", False)):
        indices = [i for i, hit in enumerate(matched) if hit == repeated]
        ids = [dev[i] for i in indices]
        truth = {g: labels[g] for g in ids}
        row = {"n": len(ids), "groups": len({dev_groups[g] for g in ids}),
               "support": dict(Counter(truth.values()))}
        for model, probs in predictions.items():
            scores = score_predictions(probs[indices], ids, truth)
            row[model] = {k: scores[k] for k in ("accuracy", "macro_f1")}
        result[subset] = row
    return result


def run(args):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    fusion = json.loads(FUSION_CONFIG.read_text(encoding="utf-8"))
    device = setup_device(args.device)
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    train, dev = select_ids(False)
    train_groups = load_groups("train", d1=True)
    dev_groups = load_groups("dev", d1=True)
    d1_train, d1_dev = list(train_groups), list(dev_groups)
    by_id = {s.guid: s for s in load_manifests(args.data_dir)[0]}
    samples = [by_id[g] for g in train + dev]
    labels = {s.guid: s.tag for s in samples}
    for part, ids in (("train", train), ("dev", dev)):
        if Counter(labels[g] for g in ids) != lock["grouped"][part]["labels"]:
            raise ValueError("标签数量与锁定划分不一致")
    order = control_order(train, dev, d1_train, d1_dev, labels)
    result = {
        "code_sha256": source_hash(EXTRA_FILES), "split_sha256": lock["sha256"],
        "train_n": len(train), "dev_n": len(dev), "shared_dev_n": len(set(dev) & set(d1_dev)),
        "dev_overlap_counts": lock["dev_overlap_counts"],
        "config": config, "fusion": fusion, **environment(device),
    }

    # 只缓存无标签的冻结向量，两支都按主划分 train+dev 顺序校验 guid。
    features, encoders = {}, {}
    for mode in ("text", "image"):
        spec = config[mode]
        features[mode], encoders[mode] = features_for(
            samples, mode, spec, model_dir(spec), lock["sha256"]["grouped.csv"],
            config["batch_size"], device,
        )
        print(mode, encoders[mode], flush=True)
    result["encoders"] = encoders
    out = PROJECT / "outputs" / "fusion" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    main, probabilities = fit_split(
        out / "grouped", train, dev, labels, features["text"], features["image"],
        encoders, config, device, d1=False,
    )
    main["M4"] = evaluate_late(out / "grouped", dev, labels, main, probabilities, fusion)
    result["grouped"] = main

    # D1 可以复用原始冻结向量，不能复用在主划分训练过的任何参数或概率。
    print("D1 普通分层，独立重训 M1 和 M3", flush=True)
    result["d1_random"], d1_probs = fit_split(
        out / "d1_random", d1_train, d1_dev, labels, features["text"][order],
        features["image"][order], encoders, config, device, d1=True,
    )
    result["d1_subsets"] = overlap_scores(
        train_groups, dev_groups, labels, d1_probs, lock["dev_overlap_counts"]["d1_random"],
    )
    save_json(out / "summary.json", result)
    print("本地运行目录", out.relative_to(PROJECT))
    if args.save_summary:
        save_json(PROJECT / "results/fusion.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--save-summary", action="store_true", help="更新脱敏汇总")
    run(parser.parse_args())
