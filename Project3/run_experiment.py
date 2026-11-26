import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

# 在导入 PyTorch 前设置 CUDA 矩阵运算的确定性配置
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
import torchvision
from torch import nn

from analysis import curves, evaluate, schedule_comparison, write_csv, write_json
from data_utils import dataset, loader, stratified_split
from models import Classifier

ROOT = Path(__file__).resolve().parent


def epoch(model, batches, device, optimizer=None):
    # 传入优化器时执行训练，否则切换到评估模式并关闭梯度记录
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = count = 0
    with torch.set_grad_enabled(training):
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            # 按实际样本数累加损失，避免最后一个不足整批的批次影响均值
            count += len(y)
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
    return loss_sum / count, correct / count


def fit(args, train_ids, val_loader, device, out, aug, schedule, residual):
    name = f"{'residual' if residual else 'plain'}_{aug}_{schedule}"
    folder = out / name
    folder.mkdir(exist_ok=True)
    completed = folder / "result.json"
    # 复用已经完成的实验组，便于中断后继续运行其余组
    if completed.exists():
        return json.loads(completed.read_text(encoding="utf-8"))
    # 各组从相同种子初始化，保持样本顺序和初始卷积权重可比
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = Classifier(residual).to(device)
    batches = loader(dataset(args.data, True, aug), train_ids, args.batch_size, True,
                     args.seed, args.workers, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0005)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
                 if schedule == "cosine" else None)
    history = []
    best = -1
    start = time.perf_counter()
    # 每轮先更新模型，再用独立验证集记录选模指标
    for step in range(1, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        loss, acc = epoch(model, batches, device, optimizer)
        val_loss, val_acc = epoch(model, val_loader, device)
        history.append(dict(epoch=step, lr=lr, train_loss=loss, train_accuracy=acc,
                            val_loss=val_loss, val_accuracy=val_acc))
        # 只按验证集准确率保存权重，同分保留较早轮次
        if val_acc > best:
            best, best_epoch = val_acc, step
            torch.save(model.state_dict(), folder / "best.pt")
        if scheduler:
            # 更新下一轮学习率，history 中保留本轮实际使用的学习率
            scheduler.step()
        print(f"{name} {step}/{args.epochs}  train={acc:.2%} val={val_acc:.2%}", flush=True)
    result = dict(name=name, augmentation=aug, schedule=schedule, residual=residual,
                  parameters=sum(p.numel() for p in model.parameters()), best_epoch=best_epoch,
                  val_accuracy=best, seconds=round(time.perf_counter()-start, 2))
    write_csv(folder / "history.csv", history)
    curves(history, folder)
    write_json(completed, result)
    return result


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 受控对照实验")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick", action="store_true", help="使用小样本验证全部代码流程")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 2 if args.quick else 40
    if args.epochs < 2 or args.batch_size < 1 or args.workers < 0 or args.lr <= 0:
        parser.error("epochs 至少为 2，batch-size 与 lr 应为正，workers 应为非负数")
    args.data = args.data.resolve()
    out = args.output or ROOT / "outputs" / ("quick" if args.quick else "full") / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    config = dict(data=str(args.data), quick=args.quick, epochs=args.epochs, seed=args.seed,
                  split_seed=args.split_seed, batch_size=args.batch_size, lr=args.lr,
                  workers=args.workers, optimizer="AdamW", weight_decay=0.0005,
                  device=str(device), hardware=torch.cuda.get_device_name(device)
                  if device.type == "cuda" else platform.processor(), torch=str(torch.__version__),
                  torchvision=torchvision.__version__, python=platform.python_version())
    config_path = out / "config.json"
    # 检查已有配置，防止同一输出目录混入不同环境或参数的结果
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        parser.error("输出目录已有不同配置，请通过 --output 指定新目录")
    write_json(config_path, config)
    clean = dataset(args.data, True)
    # 保存实际划分索引，使所有对照组和后续遮挡分析沿用同一划分
    train_ids, val_ids = stratified_split(clean.targets, args.split_seed, args.quick)
    np.savez(out / "split.npz", train=train_ids, val=val_ids)
    val_loader = loader(clean, val_ids, args.batch_size, False, args.seed, args.workers, device)

    def train(aug, schedule="fixed", residual=False):
        return fit(args, train_ids, val_loader, device, out, aug, schedule, residual)

    # 先比较四种增强，再在入选增强上比较学习率策略和残差结构
    results = [train(aug) for aug in ("none", "crop", "flip", "both")]
    best_aug = max(results, key=lambda r: r["val_accuracy"])
    cosine = train(best_aug["augmentation"], "cosine")
    plain = max((best_aug, cosine), key=lambda r: r["val_accuracy"])
    residual = train(plain["augmentation"], plain["schedule"], residual=True)
    results.extend([cosine, residual])
    write_csv(out / "comparison.csv", results)
    schedule_comparison(out, best_aug, cosine)
    final = max(results, key=lambda r: r["val_accuracy"])
    write_json(out / "selection.json", dict(augmentation_reference=best_aug["name"],
               scheduler_challenger=cosine["name"], architecture_reference=plain["name"],
               architecture_challenger=residual["name"], final=final["name"]))
    # 所有配置都选定后，才读取官方测试集并生成最终指标
    model = Classifier(final["residual"]).to(device)
    model.load_state_dict(torch.load(out / final["name"] / "best.pt", map_location=device,
                                    weights_only=True))
    test = dataset(args.data, False)
    ids = np.arange(len(test))
    if args.quick:
        ids = np.sort(np.concatenate([np.flatnonzero(np.array(test.targets) == k)[:10]
                                      for k in range(10)]))
    batches = loader(test, ids, args.batch_size, False, args.seed, args.workers, device)
    test_dir = out / "test"
    test_dir.mkdir(exist_ok=True)
    evaluate(model, batches, test, ids, device, test_dir, args.seed)
    print(f"Finished: {out}", flush=True)


if __name__ == "__main__":
    main()
