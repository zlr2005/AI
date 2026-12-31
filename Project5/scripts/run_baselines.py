"""阶段 04。离线执行 32 条试跑或固定划分的 M0/M1/M2。"""

import argparse
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["HF_HUB_OFFLINE"] = "1"

import torch

from scripts.download_models import CONFIG, model_dir
from src.baselines import majority_label, train_head
from src.data import DEFAULT_DATA, LABELS, PROJECT, load_manifests, validate_submission
from src.features import features_for
from src.metrics import evaluate_by_guid
from src.splits import LOCK_PATH, load_ids


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def source_hash(extra_files=()):
    # 统一换行，兼容 Windows Git 检出。只记录代码与配置摘要，不记录用户路径。
    files = ["scripts/run_baselines.py", "scripts/download_models.py", "src/baselines.py",
             "src/features.py", "src/splits.py", "src/data.py", "src/metrics.py",
             "configs/baselines.json", "requirements.txt"]
    digest = sha256()
    for name in [*files, *extra_files]:
        digest.update(name.encode() + b"\0")
        digest.update((PROJECT / name).read_text(encoding="utf-8").encode("utf-8") + b"\0")
    return digest.hexdigest()


def select_ids(smoke):
    train = load_ids("train")
    if smoke:
        return train[:24], train[24:32]
    dev = load_ids("dev")
    if len(train) != 2800 or len(dev) != 600 or set(train) & set(dev):
        raise ValueError("主划分异常")
    return train, dev


def check_format(pred):
    # 用合成的递减编号测试模板替换，不访问官方测试图文，不写出测试预测。
    template = "guid,tag\n" + "".join(f"{i},null\n" for i in range(len(pred), 0, -1))
    filled = "guid,tag\n" + "".join(f"{len(pred)-k},{y}\n" for k, y in enumerate(pred))
    validate_submission(template.encode(), filled.encode())


def setup_device(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请先检查 GPU 环境或显式指定 --device cpu")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    return device


def environment(device):
    return {
        "python": platform.python_version(), "platform": platform.system(),
        "packages": {k: version(k) for k in ("torch", "transformers", "tokenizers",
                                            "huggingface-hub", "Pillow", "emoji", "numpy")},
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        "cuda": torch.version.cuda if device.type == "cuda" else None,
    }


def score_predictions(probs, dev_ids, truth, path=None):
    pred = [LABELS[i] for i in probs.argmax(1).tolist()]
    scores = evaluate_by_guid(truth, dict(zip(dev_ids, pred, strict=True)))
    if path is not None:
        save_json(path, {"ids": dev_ids, "labels": pred, "probability_order": LABELS,
                         "probabilities": probs.tolist()})
    return scores


def fit_model(model_id, features, train_y, dev_ids, dev_y, config, device, out, **kwargs):
    state, probs, training, history = train_head(features, train_y, dev_y, config, device, **kwargs)
    truth = dict(zip(dev_ids, dev_y, strict=True))
    scores = score_predictions(probs, dev_ids, truth, out / f"{model_id}_dev.json" if out else None)
    if scores["macro_f1"] != history[training["best_epoch"] - 1]["macro_f1"]:
        raise ValueError("重载最佳权重后的评分不一致")
    if out is None:
        check_format([LABELS[i] for i in probs.argmax(1).tolist()])
    else:
        torch.save(state, out / f"{model_id}.pt")
        save_json(out / f"{model_id}_history.json", history)
    print(model_id, training, scores, flush=True)
    return probs, {"head": training, "scores": scores}


def run(args):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if args.smoke:
        config["max_epochs"] = 1
    device = setup_device(args.device)
    train_ids, dev_ids = select_ids(args.smoke)
    ids = train_ids + dev_ids
    by_id = {s.guid: s for s in load_manifests(args.data_dir)[0]}
    samples = [by_id[g] for g in ids]
    train_y = [by_id[g].tag for g in train_ids]
    dev_y = [by_id[g].tag for g in dev_ids]
    truth = dict(zip(dev_ids, dev_y, strict=True))
    split_hash = json.loads(LOCK_PATH.read_text())["sha256"]["grouped.csv"]
    majority = majority_label(train_y)
    result = {
        "split_sha256": split_hash, "code_sha256": source_hash(),
        "train_n": len(train_ids), "dev_n": len(dev_ids), "config": config,
        **environment(device),
        "M0": {"constant": majority, "scores": evaluate_by_guid(truth, dict.fromkeys(dev_ids, majority))},
    }
    print("train/dev:", len(train_ids), len(dev_ids), "M0:", result["M0"], flush=True)
    out = None
    if not args.smoke:
        out = PROJECT / "outputs" / "baselines" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        out.mkdir(parents=True)
        save_json(out / "dev.json", {"ids": dev_ids, "labels": dev_y})
    for model_id, mode in (("M1", "text"), ("M2", "image")):
        spec = config[mode]
        features, extraction = features_for(
            samples, mode, spec, model_dir(spec), split_hash,
            config["batch_size"], device, cache=not args.smoke,
        )
        print(model_id, extraction, flush=True)
        _, fitted = fit_model(model_id, features, train_y, dev_ids, dev_y, config, device, out)
        result[model_id] = {
            "encoder": extraction, **fitted,
            "total_params": extraction["encoder_params"] + fitted["head"]["trainable_params"],
        }
        del features
    if args.smoke:
        print("32 条训练样本检查完成，未写入开发集结果或特征缓存")
    else:
        save_json(out / "summary.json", result)
        print("本地运行目录", out.relative_to(PROJECT))
        if args.save_summary:
            save_json(PROJECT / "results" / "baselines.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--smoke", action="store_true", help="仅使用训练集 24+8 条")
    actions.add_argument("--save-summary", action="store_true", help="更新无样本明细的汇总")
    run(parser.parse_args())
