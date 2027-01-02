"""阶段 12。四格通道对照、无原图对照、I3 选择性翻转。"""
import argparse
from datetime import datetime
from functools import partial
from pathlib import Path
from importlib.metadata import version
from time import perf_counter

from scripts.run_baselines import fit_model, setup_device, save_json, source_hash, environment
from scripts.download_models import model_dir
from scripts.run_diagnostics import read, load_inputs
from src.data import PROJECT, DEFAULT_DATA, LABELS
from src.features import features_for, input_identity, load_encoder
from src.auxiliary import AuxiliaryHead, selective_flip, subsets, with_presence
from src.fusion import EarlyFusionHead
from src.preprocessing import epoch_selector
from src.view_features import image_features
from src.diagnostics import compare
import torch


@torch.no_grad()
def encode(strings, proc, model, device, limit):
    # 空行不送进分词器；补零后附加显式存在位。
    indices = [i for i, s in enumerate(strings) if s.strip()]
    x = torch.zeros(len(strings), model.config.hidden_size)
    for start in range(0, len(indices), 32):
        ix = indices[start:start+32]
        batch = proc([strings[i] for i in ix], padding=True, truncation=True,
                     max_length=limit, return_tensors="pt").to(device)
        h = model(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        x[ix] = ((h*mask).sum(1)/mask.sum(1)).cpu()
    return with_presence(x, strings)


def run(args):
    device = setup_device(args.device)
    train, dev, lookup, y, t, v, _, _, meta = load_inputs(args)
    n = len(train)
    ids = train + dev
    samples = [lookup[i] for i in ids]
    cfg, split = meta["config"], meta["split_sha256"]
    spec = read(PROJECT / "configs/auxiliary.json")
    prep = read(PROJECT / "configs/preprocessing.json")
    root = PROJECT / "outputs/auxiliary"
    out = root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir()
    print(out, flush=True)
    identity = input_identity(samples, "image")
    vectors, costs, predictions, runs = {}, {}, {}, {}
    folder = model_dir(cfg["text"])
    proc, model = load_encoder("text", cfg["text"], folder, device)
    for key in ("caption", "ocr"):
        artifact = read(root / f"{key}.json")
        package = "rapidocr" if key == "ocr" else "transformers"
        if artifact["stats"]["implementation"] != version(package):
            raise ValueError(f"请使用当前 {package} 重新提取 {key}")
        strings = artifact["values"]
        if (artifact["ids"] != ids or artifact["images"] != identity
                or artifact["config"] != spec or len(strings) != len(ids)):
            raise ValueError("辅助通道顺序、图像或配置不匹配")
        start = perf_counter()
        vectors[key] = encode(strings, proc, model, device, spec["aux_limit"])
        costs[key] = dict(**artifact["stats"], train_present=sum(map(bool, strings[:n])),
                          dev_present=sum(map(bool, strings[n:])), encode_seconds=round(perf_counter()-start, 3))
    del model
    flags = vectors["ocr"][:, -1].bool().tolist()
    aux = [t, v, vectors["caption"], vectors["ocr"]]
    widths = [z.size(1) for z in aux]

    def fit(name, data, head, selector=None, reference=None):
        probs, row = fit_model(name, data, y[:n], dev, y[n:], cfg, device, out,
                               head_factory=head, epoch_features=selector)
        pred = [LABELS[i] for i in probs.argmax(1).tolist()]
        predictions[name] = pred
        row["subsets"] = subsets(y[n:], pred, flags[n:])
        if reference:
            row["reference"] = reference
            row["change"] = compare(y[n:], predictions[reference], pred)[0]
        runs[name] = row

    for name, switches in (("base", (1,1,0,0)), ("X4", (1,1,1,0)), ("X5", (1,1,0,1)),
                           ("X6", (1,1,1,1)), ("text", (1,0,0,0)), ("text_caption", (1,0,1,0))):
        head = partial(AuxiliaryHead, widths=widths, enabled=switches)
        x = torch.cat([z if on else torch.zeros_like(z) for z, on in zip(aux, switches)], 1)
        fit(name, x, head, reference="text" if name == "text_caption" else
            "base" if name.startswith("X") else None)
        runs[name]["enabled"] = switches

    raw, _ = features_for(samples, "text", cfg["text"], folder, split, cfg["batch_size"], device)
    aug = prep["augmentation"]
    views, _ = image_features(samples[:n], prep["image_views"], aug, model_dir(cfg["image"]),
                              cfg, split, device)
    base = torch.cat((raw, v), 1)
    head = partial(EarlyFusionHead, text_dim=raw.size(1), image_dim=v.size(1))
    flip = (views["I3"], cfg["seed"], aug["flip_probability"])
    fit("I0", base, head)
    fit("I3", base, head, epoch_selector(*flip), "I0")
    fit("selective", base, head, selective_flip(*flip, flags[:n]), "I3")
    files = ("scripts/extract_auxiliary.py", "scripts/run_auxiliary.py", "src/auxiliary.py",
             "src/diagnostics.py", "src/preprocessing.py", "src/view_features.py", "src/fusion.py",
             "scripts/run_diagnostics.py", "configs/auxiliary.json", "configs/preprocessing.json",
             "configs/gating.json", "src/gating.py")
    summary = dict(code_sha256=source_hash(files), split_sha256=split, train_n=n, dev_n=len(dev),
                   config=cfg, auxiliary=spec, costs=costs, runs=runs, environment=environment(device))
    save_json(out / "summary.json", summary)
    if args.save_summary:
        save_json(PROJECT / "results/auxiliary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gating-dir", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--save-summary", action="store_true")
    run(parser.parse_args())
