"""只读复核课程数据，生成不含原始样本的 Markdown 汇总。"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re
import sys

from src.data import DEFAULT_DATA, LABELS, PROJECT, Sample, load_manifests


@dataclass(frozen=True)
class Fingerprint:
    text: bytes
    file: bytes
    pixels: bytes


def text_stats(text: str) -> Counter:
    """固定初筛规则。这里只做计数，绝不改写模型输入。"""
    def count(pattern: str) -> int:
        return len(re.findall(r"\w+", re.sub(pattern, "", text)))

    drop = count(r"https?://\S+|@\w+|#\w+|^RT\b")
    keep = count(r"https?://\S+|@\w+|^RT\b")
    markers = {
        "hashtag": r"#\w+", "user": r"@\w+", "url": r"https?://",
        "retweet": r"^RT\s", "punct": r"[!?]{2,}",
    }
    stats = Counter({k: int(bool(re.search(p, text, re.I))) for k, p in markers.items()})
    stats.update({
        "empty_drop": drop == 0, "short_drop": drop <= 3,
        "empty_keep": keep == 0, "short_keep": keep <= 3,
        "restored": drop == 0 and keep > 0,
        "hash_empty": "#" in text and drop == 0,
    })
    return stats


def inspect(sample: Sample) -> tuple[str, Fingerprint | None, Counter]:
    text, encoding = sample.read_text()
    raw = sample.image_path.read_bytes()
    with sample.read_image(raw) as rgb:
        if sample.tag is None:  # 测试集只核验输入可读性
            return encoding, None, Counter()
        pixels = sha256(f"{rgb.width}x{rgb.height}:".encode("ascii"))
        pixels.update(rgb.tobytes())
        fp = Fingerprint(sha256(text.encode("utf-8")).digest(),
                         sha256(raw).digest(), pixels.digest())
    return encoding, fp, text_stats(text)


def duplicate_stats(records: list[tuple[Fingerprint, str]]) -> Counter:
    stats = Counter()
    by_text = defaultdict(list)
    by_pair = defaultdict(list)
    for fp, tag in records:
        by_text[fp.text].append((fp.pixels, tag))
        by_pair[fp.text, fp.pixels].append(tag)

    def add(name: str, size: int) -> None:
        stats[name + "_groups"] += 1
        stats[name + "_rows"] += size

    for name in ("text", "file", "pixels"):
        for n in Counter(getattr(fp, name) for fp, _ in records).values():
            if n > 1:
                add(name, n)
    for group in by_text.values():
        if len({tag for _, tag in group}) < 2:
            continue
        add("mixed", len(group))
        # 在每个文本组内计无序对；同像素或同标签不能计入异图异标签对。
        pairs = sum(p != q and y != z for (p, y), (q, z) in combinations(group, 2))
        if pairs:
            add("contrast", len(group))
            stats["contrast_pairs"] += pairs
    for tags in by_pair.values():
        if len(set(tags)) > 1:
            add("conflict", len(tags))
            stats["+".join(sorted(set(tags)))] += 1
    return stats


def audit(root: Path, *, workers: int = 4) -> Counter:
    if workers < 1:
        raise ValueError("workers 必须为正数")
    root = root.expanduser().resolve()
    train, test = load_manifests(root)
    files = {p.name for p in (root / "data").iterdir() if p.is_file()}
    texts = {name[:-4] for name in files if name.endswith(".txt")}
    images = {name[:-4] for name in files if name.endswith(".jpg")}
    ids = {s.guid for s in train + test}
    if ids - texts or ids - images or texts != images:
        raise ValueError(f"清单缺文本 {len(ids - texts)}，缺图片 {len(ids - images)}，"
                         f"目录中未配对编号 {len(texts ^ images)} 个")
    stats = Counter(train=len(train), test=len(test), total=len(texts), extra=len(texts - ids))
    stats.update(s.tag for s in train)
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, samples in (("train", train), ("test", test)):
            for sample, (encoding, fp, counts) in zip(samples, pool.map(inspect, samples), strict=True):
                stats[f"{name}_{encoding}"] += 1
                if fp is not None:
                    records.append((fp, sample.tag))
                    stats.update(counts)
    stats.update(duplicate_stats(records))
    return stats


def markdown(s: Counter) -> str:
    labels = "\n".join(f"| {label} | {s[label]} | {s[label]/s['train']:.3%} |" for label in LABELS)
    groups = [
        ("text", "文本相同"), ("file", "图片文件字节相同"),
        ("pixels", "校正方向后的 RGB 尺寸与像素相同"),
        ("mixed", "同文且组内有不同标签"),
        ("contrast", "同文组中有异图异标签对"),
        ("conflict", "同文同像素且标签冲突"),
    ]
    table = "\n".join(
        f"| {name} | {s[k + '_groups']} | {s[k + '_rows']} |" for k, name in groups
    )
    return f"""# 数据检查统计

## 清单与配对

目录中有 {s['total']} 对同名图文，训练 {s['train']} 对，测试 {s['test']} 对。
另有 {s['extra']} 对未列入清单，只核对文件名，不参与训练或统计。
两份清单均通过表头、编号唯一性、标签合法性和跨清单编号互斥检查。
所有清单样本均有非空可解码文本及可完整解码的图片。

| 清单 | UTF-8 | GB18030 回退 | 总数 |
|---|---:|---:|---:|
| 训练 | {s['train_utf-8']} | {s['train_gb18030']} | {s['train']} |
| 测试 | {s['test_utf-8']} | {s['test_gb18030']} | {s['test']} |

测试清单的标签全部为 null。仅检查格式、配对和可读性，保留原始顺序。以下统计仅使用训练集。

## 训练标签与文本

| 标签 | 条数 | 占比 |
|---|---:|---:|
{labels}

含话题 {s['hashtag']} 条，含用户提及 {s['user']} 条，含网址 {s['url']} 条，
以 RT 和空白开头 {s['retweet']} 条，含连续问号或感叹号 {s['punct']} 条。各项可重叠。

| 去除网址、用户提及、开头 RT 后 | 无词 | 至多 3 词（含无词） |
|---|---:|---:|
| 另去除话题 | {s['empty_drop']} | {s['short_drop']} |
| 保留话题词 | {s['empty_keep']} | {s['short_keep']} |

含井号且删除后无词的有 {s['hash_empty']} 条；保留话题后从无词变为有词的有 {s['restored']} 条。
前者按字符出现计，后者按词数变化计。正则词数仅用于初筛，尚未验证保留话题对分类的影响。

## 重复与冲突

| 分组条件 | 组数 | 涉及样本数 |
|---|---:|---:|
{table}

同文且图像与标签均不同的无序样本对有 {s['contrast_pairs']} 对。组内可共用样本，不能把每对当成独立观测。

| 同文同像素的冲突标签集合 | 组数 |
|---|---:|
| negative + positive | {s['negative+positive']} |
| negative + neutral | {s['negative+neutral']} |
| neutral + positive | {s['neutral+positive']} |
| negative + neutral + positive | {s['negative+neutral+positive']} |

各行独立统计，不可将行数相加。文本比较前只解码并去首尾空白。
图片分别比较原始字节与校正 EXIF 方向后的 RGB 尺寸及像素，均使用 SHA-256。
像素差异不代表内容必然不同，标签冲突也不能直接认定为标错。本阶段保留所有原始记录，未划分或训练。
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-stats", action="store_true", help="更新 results/data_audit.md")
    args = parser.parse_args()
    try:
        stats = audit(args.data_dir, workers=args.workers)
        if (stats["train"], stats["test"]) != (4000, 511):
            raise ValueError("清单规模不符，请检查训练集 4000 行、测试集 511 行（均不含表头）")
        summary = markdown(stats)
        if args.save_stats:
            dest = PROJECT / "results" / "data_audit.md"
            dest.parent.mkdir(exist_ok=True)
            dest.write_text(summary, encoding="utf-8", newline="\n")
        print(summary)
    except (OSError, ValueError) as exc:
        print(f"复核失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
