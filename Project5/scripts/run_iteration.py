"""用同一份阶段 08 冻结特征，复跑 M6 与随机缺图训练。"""
import argparse
from datetime import datetime
from pathlib import Path

from scripts.run_baselines import environment, fit_model, save_json, setup_device, source_hash
from scripts.run_diagnostics import load_inputs, read
from src.data import DEFAULT_DATA, LABELS, PROJECT
from src.iteration import ImageDropHead, paired
import torch


FILES = ("scripts/run_diagnostics.py", "scripts/run_iteration.py", "src/iteration.py",
         "src/gating.py", "src/fusion.py", "src/diagnostics.py", "src/preprocessing.py",
         "configs/iteration.json", "configs/gating.json", "configs/preprocessing.json")


def run(args):
    device = setup_device(args.device)
    train, dev, _, y, t, v, _, score, meta = load_inputs(args)
    n = len(train)
    cfg, settings = meta["config"], meta["settings"]
    plan = read(PROJECT / "configs/iteration.json")
    rows = read(args.diagnostics_dir / "details.json")["rows"]
    reference = read(args.diagnostics_dir / "summary.json")
    if (reference["split_sha256"] != meta["split_sha256"] or reference["settings"] != settings
            or [r["guid"] for r in rows] != dev or [r["truth"] for r in rows] != y[n:]):
        raise ValueError("阶段 09 配置、行序或标签不匹配")
    x = torch.cat((t, v, score), 1)
    out = PROJECT / "outputs/iteration" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    runs, preds = {}, {}
    for name, p in (("M6", 0.0), ("M6-drop", plan["image_drop"])):
        head = None

        def factory(features, hidden, dropout):
            nonlocal head
            head = ImageDropHead(features, hidden, dropout, probability=p,
                                          mask_seed=plan["mask_seed"], text_dim=t.size(1),
                                          image_dim=v.size(1), gate_dim=settings["gate_dim"])
            return head

        probs, info = fit_model(name, x, y[:n], dev, y[n:], cfg, device, out, head_factory=factory)
        if p and head.seen != n * info["head"]["epochs"]:
            raise ValueError("遮蔽计数与训练轮数不一致")
        runs[name] = {**info["head"], "probability": p, "masked": head.masked,
                      "exposures": n * info["head"]["epochs"]}
        preds[name] = [LABELS[i] for i in probs.argmax(1).tolist()]
        if name == "M6":
            ref = torch.tensor([r["probabilities"]["M6"] for r in rows])
            torch.testing.assert_close(probs, ref, atol=1e-5, rtol=1e-5)
            runs[name]["max_probability_diff"] = (probs-ref).abs().max().item()

    report, cases = paired(rows, preds["M6"], preds["M6-drop"], plan)
    report.update(code_sha256=source_hash(FILES), split_sha256=meta["split_sha256"],
                  diagnostics_sha256=reference["code_sha256"], config=cfg, settings=settings,
                  plan=plan, runs=runs, environment=environment(device))
    save_json(out / "cases.json", cases)
    save_json(out / "summary.json", report)
    if args.save_summary:
        save_json(PROJECT / "results/iteration.json", report)
    print(report["checks"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--gating-dir", type=Path, required=True)
    parser.add_argument("--diagnostics-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--save-summary", action="store_true")
    run(parser.parse_args())
