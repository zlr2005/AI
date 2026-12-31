"""从课程训练清单重建阶段 03 的固定划分，不训练或读取测试图文。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

from src.data import DEFAULT_DATA, LABELS, inspect_sample, load_manifests
from src.splits import (
    LOCK_PATH, MANIFEST_DIR, SEED, SPLITS, check_splits, connected_groups,
    grouped_split, leakage, manifest_bytes, random_control, source_digest,
)


def build(root: Path, workers: int) -> tuple[dict, dict[str, bytes]]:
    train, test = load_manifests(root)
    if len(train) != 4000 or len(test) != 511:
        raise ValueError("课程清单应有 4000 条训练样本和 511 条测试样本")
    labels = {s.guid: s.tag for s in train}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fingerprints = {s.guid: result[2] for s, result in
                        zip(train, pool.map(inspect_sample, train), strict=True)}
    groups = connected_groups(fingerprints)
    main = grouped_split(labels, groups)
    d1 = random_control(labels, main)
    check_splits(labels, fingerprints, groups, main, d1, {s.guid for s in test})
    files = {
        "grouped.csv": manifest_bytes(main, groups),
        "d1_random.csv": manifest_bytes(d1, groups),
    }

    summary = {}
    for name in SPLITS:
        ids = [g for g in main if main[g] == name]
        counts = Counter(labels[g] for g in ids)
        summary[name] = {
            "samples": len(ids), "groups": len({groups[g] for g in ids}),
            "labels": {y: counts[y] for y in LABELS},
        }
    sizes = Counter(groups.values())
    if [summary[s]["samples"] for s in SPLITS] != [2800, 600, 600]:
        raise ValueError("主划分人数不符合 70/15/15 配额")
    lock = {
        "version": 1, "seed": SEED, "label_order": list(LABELS),
        "groups": len(sizes), "multi_sample_groups": sum(n > 1 for n in sizes.values()),
        "largest_group": max(sizes.values()),
        "grouped": summary,
        "dev_overlap_counts": {
            "grouped": leakage(main, groups, fingerprints),
            "d1_random": leakage(d1, groups, fingerprints),
        },
        "training_source_sha256": source_digest(labels, fingerprints),
        "sha256": {name: sha256(raw).hexdigest() for name, raw in files.items()},
    }
    return lock, files


def save(lock: dict, files: dict[str, bytes], directory: Path, lock_path: Path) -> None:
    """仅创建缺失文件。已锁定的清单或统计不一致时拒绝覆盖。"""
    if lock_path.exists() and json.loads(lock_path.read_text(encoding="utf-8")) != lock:
        raise ValueError("与发布的划分摘要不一致，请核对数据、环境和算法版本")
    for name, raw in files.items():
        path = directory / name
        if path.exists() and path.read_bytes() != raw:
            raise ValueError(f"{name} 与重建结果不符，保留原文件")
    directory.mkdir(parents=True, exist_ok=True)
    for name, raw in files.items():
        path = directory / name
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(raw)
    if not lock_path.exists():
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(lock, stream, indent=2)
            stream.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save", action="store_true", help="在本地生成清单并校验已发布的摘要")
    args = parser.parse_args()
    try:
        lock, files = build(args.data_dir, args.workers)
        if args.save:
            save(lock, files, MANIFEST_DIR, LOCK_PATH)
        elif LOCK_PATH.exists() and json.loads(LOCK_PATH.read_text(encoding="utf-8")) != lock:
            raise ValueError("与已发布的划分摘要不一致")
        print(json.dumps(lock, indent=2))
    except (OSError, ValueError) as exc:
        print(f"划分失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
