"""阶段 06。固定 M3 的文本、图像与交叉对照，只使用主划分 train/dev。"""

import argparse
from datetime import datetime
from functools import partial
import json
from pathlib import Path
from time import perf_counter

from scripts.run_baselines import (
    environment, fit_model, save_json, select_ids, setup_device, source_hash,
)
import torch

from scripts.audit_data import text_stats
from scripts.download_models import CONFIG, model_dir
from src.data import DEFAULT_DATA, LABELS, PROJECT, load_manifests
from src.features import features_for, tensor_hash
from src.fusion import EarlyFusionHead
from src.metrics import evaluate
from src.preprocessing import epoch_selector
from src.splits import LOCK_PATH
from src.view_features import image_features, text_features


PREPROCESS = PROJECT / "configs/preprocessing.json"
EXTRA_FILES = ("scripts/run_preprocessing.py", "scripts/audit_data.py", "src/preprocessing.py",
               "src/view_features.py", "src/fusion.py", "configs/preprocessing.json")


def dev_subsets(samples):
    """先按原始文字确定位置。分组不会随输入清洗版本改变。"""
    flags = [text_stats(s.read_text()[0]) for s in samples]
    return {key: [i for i, f in enumerate(flags) if f[key]]
            for key in ("short_keep", "hashtag")}


def subset_scores(probs, truth, groups):
    pred = [LABELS[i] for i in probs.argmax(1).tolist()]
    result = {}
    for name, indices in groups.items():
        if indices:
            scores = evaluate([truth[i] for i in indices], [pred[i] for i in indices])
            result[name] = {k: scores[k] for k in ("n", "accuracy", "macro_f1")}
    return result


def choose_variant(results, names, tolerance):
    """TI 的两个非基线条件分别从各自的单因素开发集结果确定。"""
    if not 0 <= tolerance < 1 or not names:
        raise ValueError("候选或容差非法")
    scores = {name: results[name]["scores"] for name in names}
    best = max(row["macro_f1"] for row in scores.values())
    close = [k for k, row in scores.items() if row["macro_f1"] == best
             or best - row["macro_f1"] < tolerance]
    return max(close, key=lambda k: (scores[k]["accuracy"], scores[k]["macro_f1"]))


def run(args):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    settings = json.loads(PREPROCESS.read_text(encoding="utf-8"))
    aug = settings["augmentation"]
    device = setup_device(args.device)
    train, dev = select_ids(False)
    split_hash = json.loads(LOCK_PATH.read_text(encoding="utf-8"))["sha256"]["grouped.csv"]
    by_id = {s.guid: s for s in load_manifests(args.data_dir)[0]}
    samples = [by_id[g] for g in train + dev]
    n = len(train)
    train_y, dev_y = [s.tag for s in samples[:n]], [s.tag for s in samples[n:]]
    groups = dev_subsets(samples[n:])
    out = PROJECT / "outputs/preprocessing" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    save_json(out / "dev.json", {"ids": dev, "labels": dev_y, "subset_indices": groups})
    print("本地运行目录", out.relative_to(PROJECT), flush=True)
    summary = {
        "code_sha256": source_hash(EXTRA_FILES), "split_sha256": split_hash,
        "train_n": n, "dev_n": len(dev), "config": config, "preprocessing": settings,
        "subsets": {k: len(v) for k, v in groups.items()}, **environment(device),
    }
    start = perf_counter()
    folders, base, costs = {}, {}, {}
    for mode in ("text", "image"):
        spec = config[mode]
        folders[mode] = model_dir(spec)
        base[mode], costs[spec["view"]] = features_for(
            samples, mode, spec, folders[mode], split_hash, config["batch_size"], device,
        )
    texts, summary["text_stats"], costs["text_views"] = text_features(
        samples, n, settings["text_views"], folders["text"], config, split_hash, device,
    )
    texts["T0"] = base["text"]
    images, costs["train_image_views"] = image_features(
        samples[:n], settings["image_views"], aug, folders["image"], config, split_hash, device,
    )
    summary["encoders"] = costs
    summary["preparation_seconds"] = round(perf_counter() - start, 3)
    summary["dev_I0_sha256"] = tensor_hash(base["image"][n:])
    head = partial(EarlyFusionHead, text_dim=config["text"]["dim"], image_dim=config["image"]["dim"])
    results = {}
    summary["runs"] = results

    def fit(name, text, image):
        print("M3", name, text, image, flush=True)
        choose = None
        if image != "I0":
            prob = aug["flip_probability"] if image == "I3" else None
            choose = epoch_selector(images[image], config["seed"], prob)
        x = torch.cat((texts[text], base["image"]), dim=1)
        probs, fitted = fit_model(name, x, train_y, dev, dev_y, config, device, out,
                                  head_factory=head, epoch_features=choose)
        frozen = costs["T0"]["encoder_params"] + costs["I0"]["encoder_params"]
        results[name] = {
            "text": text, "image": image, **fitted,
            "total_params": frozen + fitted["head"]["trainable_params"],
            "subsets": subset_scores(probs, dev_y, groups),
        }

    fit("T0-I0", "T0", "I0")
    text_candidates = [t for t in settings["text_views"] if t != "T0"]
    image_candidates = [v for v in settings["image_views"] if v != "I0"]
    for name in text_candidates:
        fit(name, name, "I0")
    for name in image_candidates:
        fit(name, "T0", name)
    tolerance = settings["macro_f1_tolerance"]
    best_t = choose_variant(results, text_candidates, tolerance)
    best_i = choose_variant(results, image_candidates, tolerance)
    fit("TI", best_t, best_i)
    summary["TI"] = {"text": best_t, "image": best_i, "cells": ["T0-I0", best_t, best_i, "TI"]}
    print("四格对照", summary["TI"])
    save_json(out / "summary.json", summary)
    if args.save_summary:
        save_json(PROJECT / "results/preprocessing.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--save-summary", action="store_true", help="更新阶段 06 脱敏汇总")
    run(parser.parse_args())
