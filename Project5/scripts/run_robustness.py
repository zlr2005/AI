"""阶段 07。固定 M3，先比较 L0–L3，再从普通交叉熵出发比较 N0–N3。"""

import argparse
from collections import Counter
from datetime import datetime
from functools import partial
import json
from math import ceil
from pathlib import Path

from scripts.run_baselines import (
    environment, fit_model, save_json, select_ids, setup_device, source_hash,
)
import torch
from torch import nn

from scripts.download_models import CONFIG, model_dir
from src.data import DEFAULT_DATA, LABELS, PROJECT, load_manifests
from src.features import features_for
from src.fusion import EarlyFusionHead
from src.metrics import evaluate
from src.robustness import (
    FocalLoss, equivalence_check, frequency_targets, inspect_conflicts, inverse_weights, unaffected,
)
from src.splits import LOCK_PATH
from src.view_features import text_features


EXTRA_FILES = ("scripts/run_robustness.py", "src/robustness.py", "src/fusion.py",
               "src/preprocessing.py", "src/view_features.py", "configs/preprocessing.json",
               "configs/robustness.json")


def conflict_summary(groups, labels):
    return {"groups": len(groups), "members": sum(map(len, groups)),
            "labels": dict(Counter(labels[i] for rows in groups for i in rows))}


def run(args):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    settings = json.loads((PROJECT / "configs/robustness.json").read_text(encoding="utf-8"))
    views = json.loads((PROJECT / "configs/preprocessing.json").read_text())["text_views"]
    if settings["image_view"] != "I0" or settings["text_view"] not in views[1:]:
        raise ValueError("请使用阶段 06 的清洗版本和 I0 原图")
    device = setup_device(args.device)
    train, dev = select_ids(False)
    split_hash = json.loads(LOCK_PATH.read_text())["sha256"]["grouped.csv"]
    lookup = {s.guid: s for s in load_manifests(args.data_dir)[0]}
    samples = [lookup[g] for g in train + dev]
    n = len(train)
    y, truth = [s.tag for s in samples[:n]], [s.tag for s in samples[n:]]
    weights, sampling = inverse_weights(y)
    out = PROJECT / "outputs/robustness" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print("运行目录", out.relative_to(PROJECT), flush=True)
    save_json(out / "dev.json", {"ids": dev, "labels": truth})
    costs = {}
    texts, _, costs["text_views"] = text_features(
        samples, n, views, model_dir(cfg["text"]), cfg, split_hash, device)
    images, costs["I0"] = features_for(samples, "image", cfg["image"], model_dir(cfg["image"]),
                                       split_hash, cfg["batch_size"], device)
    x = torch.cat((texts[settings["text_view"]], images), dim=1)
    head = partial(EarlyFusionHead, text_dim=cfg["text"]["dim"], image_dim=cfg["image"]["dim"])
    results, predictions = {}, {}
    summary = {
        "code_sha256": source_hash(EXTRA_FILES), "split_sha256": split_hash,
        "train_n": n, "dev_n": len(dev), "config": cfg, "settings": settings,
        "train_counts": dict(Counter(y)), "class_weights": dict(zip(LABELS, weights.tolist())),
        "encoders": costs, "runs": results, "N0": "L0", **environment(device),
    }

    def fit(name, keep=None, **options):
        labels = y if keep is None else [y[i] for i in keep]
        features = x if keep is None else torch.cat((x[:n][keep], x[n:]))
        steps = ceil(len(labels) / cfg["batch_size"])
        if steps != ceil(n / cfg["batch_size"]):
            raise ValueError("排除冲突后每轮更新步数不一致")
        probs, row = fit_model(name, features, labels, dev, truth, cfg, device, out,
                               head_factory=head, **options)
        predictions[name] = [LABELS[i] for i in probs.argmax(1).tolist()]
        results[name] = {
            **row, "train_n": len(labels), "train_counts": dict(Counter(labels)),
            "steps_per_epoch": steps, "total_updates": steps * row["head"]["epochs"],
            "total_params": row["head"]["trainable_params"] + sum(
                v["encoder_params"] for v in costs.values()),
        }

    fit("L0")
    fit("L1", loss_fn=nn.CrossEntropyLoss(weight=weights))
    fit("L2", loss_fn=FocalLoss(settings["focal_gamma"]))
    fit("L3", sample_weights=sampling)

    groups = inspect_conflicts(samples[:n])
    summary["train_conflicts"] = conflict_summary(groups, y)
    summary["N2_check"] = equivalence_check(y, groups)
    print("训练冲突", summary["train_conflicts"], "等价性", summary["N2_check"], flush=True)
    if groups:
        fit("N1", keep=unaffected(n, groups))
        fit("N2", soft_targets=frequency_targets(y, groups))
    else:
        summary["skipped"] = {"N1": "no train conflicts", "N2": "no train conflicts"}
    fit("N3", loss_fn=nn.CrossEntropyLoss(label_smoothing=settings["label_smoothing"]))

    # 所有早停和模型选择完成后才计算开发集内部冲突，无需重新训练或选轮次。
    dev_groups = inspect_conflicts(samples[n:])
    summary["dev_conflicts"] = conflict_summary(dev_groups, truth)
    print("开发集冲突", summary["dev_conflicts"])
    keep = unaffected(len(dev), dev_groups)
    if dev_groups and keep:
        for name, pred in predictions.items():
            results[name]["sensitivity"] = evaluate([truth[i] for i in keep], [pred[i] for i in keep])
    save_json(out / "summary.json", summary)
    if args.save_summary:
        save_json(PROJECT / "results/robustness.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--save-summary", action="store_true", help="更新脱敏汇总")
    run(parser.parse_args())
