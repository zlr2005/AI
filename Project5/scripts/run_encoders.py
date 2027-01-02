"""阶段 11。固定训练预算，比较 X1–X3 与 M8。"""
import argparse
from datetime import datetime
from functools import partial
from pathlib import Path

from scripts.run_baselines import fit_model, save_json, setup_device, source_hash, environment
from scripts.run_diagnostics import read, load_inputs
from scripts.download_models import model_dir
from src.data import PROJECT, DEFAULT_DATA
from src.encoder_features import extract
from src.attention import LocalHead
from src.fusion import EarlyFusionHead
from src.gating import GatedHead
import torch


def run(args):
    plan = read(PROJECT / "configs/encoders.json")
    device = setup_device(args.device)
    train, dev, lookup, y, t, v, c, score, meta = load_inputs(args)
    cfg = meta["config"]
    samples = [lookup[g] for g in train + dev]
    out = PROJECT / "outputs/encoders" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    features = {"bertweet": t, "clip_image": v, "clip_text": c}
    costs, runs = {}, {}
    for name, spec in {**plan["models"], "tokens": cfg["text"], "patches": cfg["image"]}.items():
        print("extract", name, flush=True)
        features[name], costs[name] = extract(name, spec, model_dir(spec), samples, meta["split_sha256"],
            device, plan["token_limit"], meta["settings"]["text_view"])
        print(name, costs[name], flush=True)

    def fit(name, x, **kwargs):
        _, runs[name] = fit_model(name, x, y[:len(train)], dev, y[len(train):], cfg, device, out, **kwargs)

    texts = ["bertweet", "clip_text", "bert", "roberta"]
    images = ["clip_image", "resnet", "vit"]
    for name in texts + images:
        fit(name, features[name])
    top = sorted(texts, key=lambda k: -runs[k]["scores"]["macro_f1"])[:2]
    pairs = [(k, "clip_image") for k in dict.fromkeys(top + texts[:2])]
    pairs.extend(("bertweet", k) for k in images[1:])
    for a, b in pairs:
        left, right = features[a], features[b]
        dims = dict(text_dim=left.size(1), image_dim=right.size(1))
        x = torch.cat((left, right), 1)
        fit("concat_"+a+"_"+b, x, head_factory=partial(EarlyFusionHead, **dims))
        if a in texts[:2] and b == "clip_image":
            fit("gate_"+a, torch.cat((x, score), 1), head_factory=partial(
                GatedHead, name="M5", gate_dim=meta["settings"]["gate_dim"], **dims))
    local = torch.cat((features.pop("tokens"), features.pop("patches")), 1)
    for direction in ("pool", "one", "both"):
        fit("M8_"+direction, local, head_factory=partial(LocalHead, direction=direction,
            width=plan["width"], heads=plan["heads"], limit=plan["token_limit"]))
    files = ("scripts/run_encoders.py", "scripts/run_diagnostics.py", "src/encoder_features.py",
             "src/attention.py", "src/preprocessing.py", "src/gating.py", "src/fusion.py",
             "configs/gating.json", "configs/preprocessing.json", "configs/encoders.json")
    report = dict(code_sha256=source_hash(files), split_sha256=meta["split_sha256"],
                  train_n=len(train), dev_n=len(dev), config=cfg, settings=meta["settings"],
                  encoders=costs, reused=meta["encoders"], top_text=top, runs=runs,
                  environment=environment(device))
    save_json(out / "summary.json", report)
    if args.save_summary:
        save_json(PROJECT / "results/encoders.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--gating-dir", type=Path)
    parser.add_argument("--save-summary", action="store_true")
    args = parser.parse_args()
    if not args.gating_dir:
        parser.error("请指定阶段 08 的 --gating-dir")
    run(args)
