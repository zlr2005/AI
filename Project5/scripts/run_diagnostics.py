"""阶段 09，复用阶段 08 的特征，在固定开发集诊断配图贡献。"""
import argparse
from datetime import datetime
from functools import partial
import json
from pathlib import Path

from scripts.run_baselines import fit_model, save_json, select_ids, setup_device, source_hash
import torch

from src.baselines import Head
from src.data import DEFAULT_DATA, PROJECT, LABELS, load_manifests, inspect_sample
from src.features import CACHE, read_cache, tensor_hash
from src.fusion import EarlyFusionHead
from src.gating import GatedHead, similarity
from src.preprocessing import HASHTAG, URL, clean_text
from src.splits import LOCK_PATH, load_groups


from collections import Counter, defaultdict
from random import Random
from statistics import mean, pstdev

from src.diagnostics import compare, gate_chart, forward, mismatch, same_text
from src.metrics import evaluate


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def load_inputs(args):
    train, dev = select_ids(False)
    n = len(train)
    ids = train + dev
    lookup = {s.guid: s for s in load_manifests(args.data_dir)[0]}
    y = [lookup[g].tag for g in ids]
    folder = args.gating_dir
    meta = read(folder / "summary.json")
    cfg, settings = meta["config"], meta["settings"]
    if (meta["split_sha256"] != read(LOCK_PATH)["sha256"]["grouped.csv"]
            or cfg != read(PROJECT / "configs/baselines.json")
            or settings != read(PROJECT / "configs/gating.json")
            or read(folder / "dev.json")["labels"] != y[n:]):
        raise ValueError("阶段 08 配置、划分或标签不匹配")

    def cached(name, prefix, width):
        key = meta["encoders"][name]["cache_key"]
        return read_cache(CACHE / f"{prefix}-{key}.pt", key, ids, width)[0]

    td, vd = cfg["text"]["dim"], cfg["image"]["dim"]
    views = read(PROJECT / "configs/preprocessing.json")["text_views"][1:]
    t = cached("text_views", "views", td * len(views)).split(td, 1)[views.index(settings["text_view"])]
    v = cached("I0", "image", vd)
    if tensor_hash(v) != meta["shared_image_sha256"]:
        raise ValueError("图像缓存不一致")
    clip = torch.load(folder / "clip.pt", weights_only=True, map_location="cpu")
    c = clip["clip_text"]
    score = similarity(c, v, clip["ids"], ids)
    torch.testing.assert_close(score, clip["similarity"])
    return train, dev, lookup, y, t, v, c, score, meta


def prepare(args, out):
    device = setup_device(args.device)
    train, dev, lookup, y, t, v, c, score, meta = load_inputs(args)
    n = len(train)
    folder = args.gating_dir
    cfg, settings = meta["config"], meta["settings"]
    td, vd = cfg["text"]["dim"], cfg["image"]["dim"]
    tv = torch.cat((t, v), 1)
    full = torch.cat((tv, score), 1)
    heads = {}
    dims = dict(text_dim=td, image_dim=vd)
    for name, x in zip(("M1", "M2", "M3", "M5", "M6"), (t, v, tv, full, full)):
        factory = Head
        if name == "M3":
            factory = partial(EarlyFusionHead, **dims)
        elif name in ("M5", "M6"):
            factory = partial(GatedHead, name=name, gate_dim=settings["gate_dim"], **dims)
        path = folder if name in ("M5", "M6") else out
        if path == out:
            fit_model(name, x, y[:n], dev, y[n:], cfg, device, out, head_factory=factory)
        head = factory(x[:n], cfg["hidden_dim"], cfg["dropout"])
        head.load_state_dict(torch.load(path / f"{name}.pt", weights_only=True, map_location="cpu"))
        heads[name] = head.eval()
        saved = read(path / f"{name}_dev.json")
        if saved["ids"] != dev or saved["probability_order"] != list(LABELS):
            raise ValueError("预测顺序不一致")
        torch.testing.assert_close(head(x[n:]).softmax(1), torch.tensor(saved["probabilities"]),
                                   atol=1e-5, rtol=1e-5)
    return heads, [lookup[g] for g in dev], t[n:], v[n:], c[n:], score, n, meta

@torch.no_grad()
def diagnose(heads, samples, t, v, c, score, n, meta, out):
    y = [s.tag for s in samples]
    groups = load_groups("dev")
    keys = [groups[s.guid] for s in samples]
    texts, _, fp = zip(*(inspect_sample(s) for s in samples))
    pixels = [f.pixels for f in fp]
    sim = score[n:, 0].tolist()
    cuts = torch.quantile(score[:n], torch.tensor([1/3, 2/3])).tolist()
    words = [len(clean_text(x, "T2a").split()) for x in texts]
    topic = [bool(HASHTAG.search(URL.sub("", x))) for x in texts]
    report = {"split_sha256": meta["split_sha256"], "settings": meta["settings"],
              "seed": meta["config"]["seed"], "labels": LABELS, "normal": {}, "R1": {},
              "R2": {}, "R3": {}, "R4": {}, "R5": {"cuts": cuts}, "score_mean": score[:n].mean().item()}
    pred, probs, gates, kinds, masked = {}, {}, {}, {}, {}
    local = {"permutations": {}, "masked": {}, "R4": {}}

    def labels(logits):
        return [LABELS[i] for i in logits.argmax(1).tolist()]

    for name, head in heads.items():
        logits, gate = forward(head, name, t, v, c)
        pred[name] = labels(logits)
        probs[name] = logits.softmax(1).tolist()
        report["normal"][name] = evaluate(y, pred[name])
        if gate is not None:
            gates[name] = gate.tolist()
        if name in ("M1", "M2"):
            continue
        report["R1"][name], kinds[name] = compare(y, pred["M1"], pred[name])
        report["R3"][name] = {}
        for mask in ("text", "image"):
            a = forward(head, name, t, v, c, mask)[0]
            b = forward(head, name, t.roll(1, 0) if mask == "text" else t,
                        v.roll(1, 0) if mask == "image" else v,
                        c.roll(1, 0) if mask == "text" else c, mask)[0]
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            masked[name, mask] = labels(a)
            local["masked"][name + "_" + mask] = labels(a)
            report["R3"][name][mask] = {**evaluate(y, labels(a)), "max_logit_diff": (a-b).abs().max().item()}

    def stats(values):
        return {"mean": mean(values), "std": pstdev(values)}

    for mode in ("global", "within"):
        runs = []
        for seed in range(42, 52):
            perm = mismatch(keys, pixels, seed, y if mode == "within" else None)
            local["permutations"][f"{mode}_{seed}"] = perm
            row = {"seed": seed}
            for name in ("M2", "M3", "M5", "M6"):
                p = labels(forward(heads[name], name, t, v[perm], c)[0])
                m = evaluate(y, p)
                row[name] = {k: m[k] for k in ("accuracy", "macro_f1")}
                row[name].update(compare(y, pred[name], p)[0])
            runs.append(row)
        report["R2"][mode] = {"coverage": len(perm)/len(y), "runs": runs,
            "stats": {name: {k: stats([r[name][k] for r in runs])
                             for k in ("accuracy", "macro_f1", "accuracy_delta", "macro_delta")}
                      for name in ("M2", "M3", "M5", "M6")}}
    for seed in [None, *range(42, 52)]:
        s = score[n:].clone()
        if seed is None:
            s.fill_(heads["M6"].mean[-1])
        else:
            s = s[Random(seed).sample(range(len(y)), len(y))]
        p = labels(forward(heads["M6"], "M6", t, v, c, override=s)[0])
        key = "train_mean" if seed is None else str(seed)
        local["R4"][key] = p
        report["R4"][key] = {**evaluate(y, p), **compare(y, pred["M6"], p)[0],
                             "changed": sum(a != b for a, b in zip(p, pred["M6"]))}

    buckets = defaultdict(list)
    rows = []
    for i, sample in enumerate(samples):
        tags = ["0-3" if words[i] <= 3 else "4-10" if words[i] <= 10 else "11+",
                "topic" if topic[i] else "no_topic", y[i],
                ("low", "mid", "high")[sum(sim[i] > q for q in cuts)],
                "agree" if pred["M1"][i] == pred["M2"][i] else "disagree"]
        for tag in tags:
            buckets[tag].append(i)
        rows.append(dict(guid=sample.guid, truth=y[i], words=words[i], topic=topic[i], similarity=sim[i],
                         **{k: {name: vals[i] for name, vals in d.items()} for k, d in
                            (("pred", pred), ("probabilities", probs), ("gate", gates), ("error", kinds))}))
    for name, gate in gates.items():
        hist = Counter(min(9, int(x*10)) for x in gate)
        table = {}
        for tag, ix in buckets.items():
            acc = lambda p: mean(p[i] == y[i] for i in ix)
            table[tag] = dict(n=len(ix), gate=mean(gate[i] for i in ix), accuracy=acc(pred[name]),
                              text_only=acc(pred["M1"]), mask_image=acc(masked[name, "image"]),
                              mask_text=acc(masked[name, "text"]), **Counter(kinds[name][i] for i in ix))
        report["R5"][name] = {"bins": [hist[i] for i in range(10)], "groups": table}
    report["R6"], local["same_text"] = same_text(texts, pixels, y, pred)
    review = {}
    for kind in ("fixed", "broken", "both_wrong", "both_right"):
        pools = [[i for i, k in enumerate(kinds["M6"]) if k == kind and y[i] == z] for z in LABELS]
        rng = Random(42)
        for pool in pools:
            rng.shuffle(pool)
        review[kind] = [pool[j] for j in range(15) for pool in pools if j < len(pool)][:3 if kind == "both_right" else 15]
    save_json(out / "details.json", dict(rows=rows, review=review, **local))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--gating-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--save-summary", action="store_true")
    args = parser.parse_args()
    out = PROJECT / "outputs/diagnostics" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    report = diagnose(*prepare(args, out), out)
    report["code_sha256"] = source_hash(("src/diagnostics.py", "scripts/run_diagnostics.py",
        "src/fusion.py", "src/gating.py", "src/preprocessing.py", "configs/preprocessing.json",
        "configs/gating.json"))
    report["gating_code_sha256"] = read(args.gating_dir / "summary.json")["code_sha256"]
    chart = gate_chart(report["R5"])
    (out / "gates.svg").write_text(chart, encoding="utf8", newline="\n")
    save_json(out / "summary.json", report)
    if args.save_summary:
        save_json(PROJECT / "results/diagnostics.json", report)
        (PROJECT / "results/gates.svg").write_text(chart, encoding="utf8", newline="\n")
