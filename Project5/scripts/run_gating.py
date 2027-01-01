"""阶段 08。固定 M3 特征与训练预算，比较特征门控和 CLIP 相似度。"""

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
from tokenizers import Tokenizer
from transformers import CLIPTextModelWithProjection

from scripts.download_models import CONFIG, model_dir
from src.data import DEFAULT_DATA, PROJECT, load_manifests
from src.features import features_for, tensor_hash
from src.gating import GatedHead, MODELS, USES_SCORE, distribution, similarity
from src.preprocessing import clean_text
from src.splits import LOCK_PATH
from src.view_features import text_features


EXTRA_FILES = ("scripts/run_gating.py", "src/gating.py", "src/preprocessing.py",
               "src/view_features.py", "src/fusion.py", "configs/preprocessing.json",
               "configs/gating.json")


@torch.no_grad()
def clip_text(samples, folder, settings, batch_size, device):
    started = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=settings["clip_length"])
    tokenizer.enable_padding(pad_id=49407, pad_token="<|endoftext|>")
    model, info = CLIPTextModelWithProjection.from_pretrained(
        folder, local_files_only=True, weights_only=True, output_loading_info=True,
        attn_implementation="eager")
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise RuntimeError("CLIP 文本权重加载不完整")
    model.requires_grad_(False).eval().to(device)
    chunks, ids, truncated = [], [], 0
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start+batch_size]
        tokens = tokenizer.encode_batch([clean_text(s.read_text()[0], settings["text_view"])
                                         for s in batch])
        truncated += sum(bool(t.overflowing) for t in tokens)
        input_ids = torch.tensor([t.ids for t in tokens], device=device)
        mask = torch.tensor([t.attention_mask for t in tokens], device=device)
        chunks.append(model(input_ids=input_ids, attention_mask=mask).text_embeds.cpu())
        ids.extend(s.guid for s in batch)
    features = torch.cat(chunks)
    cost = {"encoder_params": sum(p.numel() for p in model.parameters()),
            "feature_shape": list(features.shape), "truncated": truncated,
            "seconds": round(perf_counter() - started, 3),
            "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2)
            if device.type == "cuda" else None}
    return features, ids, cost


@torch.no_grad()
def inspect_head(factory, x, n, cfg, name, out, probs, device):
    head = factory(x[:n], cfg["hidden_dim"], cfg["dropout"])
    head.load_state_dict(torch.load(out / f"{name}.pt", map_location="cpu", weights_only=True))
    head.to(device).eval()
    dev = x[n:].to(device)
    torch.testing.assert_close(head(dev).softmax(1).cpu(), probs)
    _, weights = head.components(dev)
    weights = weights.cpu()
    torch.save(weights, out / f"{name}_gates.pt")
    if name not in USES_SCORE:
        changed = dev.clone()
        changed[:, -1] = 0.75
        torch.testing.assert_close(head(changed), head(dev), atol=0, rtol=0)
    gate_params = sum(p.numel() for key, p in head.named_parameters()
                      if key == "bias" or key.startswith("gate."))
    return {"gate_params": gate_params, "gate_shape": list(weights.shape),
            "dev_gate": distribution(weights.mean(1)), "dev_elements": distribution(weights)}


def run(args):
    cfg = json.loads(CONFIG.read_text())
    settings = json.loads((PROJECT / "configs/gating.json").read_text())
    views = json.loads((PROJECT / "configs/preprocessing.json").read_text())["text_views"]
    if settings["image_view"] != cfg["image"]["view"] or settings["image_view"] != "I0":
        raise ValueError("阶段 08 只使用相同 I0 图像视图")
    clip_spec = {**cfg["image"], "files": {**cfg["image"]["files"], **settings["tokenizer_files"]}}
    device = setup_device(args.device)
    folder = model_dir(clip_spec)
    train, dev = select_ids(False)
    n = len(train)
    split_hash = json.loads(LOCK_PATH.read_text())["sha256"]["grouped.csv"]
    lookup = {s.guid: s for s in load_manifests(args.data_dir)[0]}
    samples = [lookup[g] for g in train + dev]
    y, truth = [s.tag for s in samples[:n]], [s.tag for s in samples[n:]]
    costs = {}
    texts, _, costs["text_views"] = text_features(
        samples, n, views, model_dir(cfg["text"]), cfg, split_hash, device)
    images, costs["I0"] = features_for(samples, "image", cfg["image"], folder, split_hash,
                                       cfg["batch_size"], device)
    clip, ids, costs["clip_text"] = clip_text(samples, folder, settings, cfg["batch_size"], device)
    score = similarity(clip, images, ids, train + dev)
    x = torch.cat((texts[settings["text_view"]], images, score), dim=1)
    if not torch.equal(x[:, cfg["text"]["dim"]:-1], images):
        raise ValueError("门控和相似度使用了不同的图像视图")
    out = PROJECT / "outputs/gating" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    save_json(out / "dev.json", {"ids": dev, "labels": truth, "similarity": score[n:, 0].tolist()})
    torch.save({"ids": ids, "clip_text": clip, "similarity": score}, out / "clip.pt")
    results = {}
    summary = {
        "code_sha256": source_hash(EXTRA_FILES), "split_sha256": split_hash, "config": cfg,
        "settings": settings, "train_n": n, "dev_n": len(dev), "encoders": costs,
        "shared_image_sha256": tensor_hash(images), "train_similarity": distribution(score[:n]),
        "dev_similarity": distribution(score[n:]), "runs": results, **environment(device),
    }
    print("本地运行目录", out.relative_to(PROJECT), costs["clip_text"], flush=True)
    for name in MODELS:
        factory = partial(GatedHead, name=name, text_dim=cfg["text"]["dim"],
                          image_dim=cfg["image"]["dim"], gate_dim=settings["gate_dim"])
        probs, row = fit_model(name, x, y, dev, truth, cfg, device, out, head_factory=factory)
        extra = costs["clip_text"]["encoder_params"] if name in USES_SCORE else 0
        total = sum(costs[k]["encoder_params"] for k in ("text_views", "I0")) + extra
        results[name] = {**row, **inspect_head(factory, x, n, cfg, name, out, probs, device),
                         "extra_encoder_params": extra, "total_params": total + row["head"]["trainable_params"]}
    save_json(out / "summary.json", summary)
    if args.save_summary:
        save_json(PROJECT / "results/gating.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--save-summary", action="store_true", help="更新脱敏汇总")
    run(parser.parse_args())
