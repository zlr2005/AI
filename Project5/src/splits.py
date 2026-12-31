"""固定分组划分与 D1 普通分层对照。这里只接受有标签的样本。"""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from src.data import LABELS, PROJECT, Fingerprint


SPLITS = ("train", "dev", "holdout")
SEED = 42
MANIFEST_DIR = PROJECT / "outputs" / "splits"
LOCK_PATH = PROJECT / "results" / "split_lock.json"


def connected_groups(fingerprints: dict[str, Fingerprint]) -> dict[str, str]:
    """相同文字、文件或像素均连边。用组内字典序最小的 guid 标识连通分量。"""
    parent = {g: g for g in fingerprints}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    seen = {}
    for g, fp in fingerprints.items():
        for field, digest in enumerate(fp):
            if not digest:
                raise ValueError("不允许空指纹")
            previous = seen.setdefault((field, digest), g)
            a, b = find(g), find(previous)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {g: find(g) for g in fingerprints}


def _quota(counts: Counter, size: int) -> Counter:
    """最大余数法。余数相同按 LABELS 的固定顺序。"""
    total = sum(counts.values())
    quota = Counter({y: counts[y] * size // total for y in LABELS})
    order = sorted(LABELS, key=lambda y: -(counts[y] * size % total))
    for y in order[:size - sum(quota.values())]:
        quota[y] += 1
    return quota


def grouped_split(labels: dict[str, str], groups: dict[str, str],
                  *, seed: int = SEED) -> dict[str, str]:
    """大组优先，控制多样本组的类别比例，再用单样本组填满剩余配额。"""
    if not labels or labels.keys() != groups.keys() or not set(labels.values()) <= set(LABELS):
        raise ValueError("标签和分组编号必须完整一致，且仅可使用训练标签")
    rng = Random(seed)
    counts = Counter(labels.values())
    size = round(len(labels) * 0.15)
    if size == 0:
        raise ValueError("样本数不足以划分三个集合")
    holdout = _quota(counts, size)
    dev = _quota(counts - holdout, size)
    target = {"train": counts - holdout - dev, "dev": dev, "holdout": holdout}
    remaining = {k: v.copy() for k, v in target.items()}

    members = defaultdict(list)
    for g in sorted(labels):
        members[groups[g]].append(g)
    multi = [ids for ids in members.values() if len(ids) > 1]
    rng.shuffle(multi)
    multi.sort(key=len, reverse=True)
    # 若只按总剩余容量分配，重复组会全部落入训练集。先单独平衡重复组。
    repeated = Counter(labels[g] for ids in multi for g in ids)
    gaps = {s: {y: repeated[y] * target[s][y] / counts[y] for y in counts}
            for s in SPLITS}
    assigned = {}
    for ids in multi:
        need = Counter(labels[g] for g in ids)
        candidates = [s for s in SPLITS if need <= remaining[s]]
        if not candidates:
            raise ValueError("无法按目标配额放置整组，停止生成，禁止拆组")

        def cost(s):
            # 本次放置引起的各类平方偏差增量。
            return sum(n * (n - 2 * gaps[s][y]) for y, n in need.items())

        rng.shuffle(candidates)
        chosen = min(candidates, key=cost)
        for y, n in need.items():
            gaps[chosen][y] -= n
        remaining[chosen].subtract(need)
        assigned.update(dict.fromkeys(ids, chosen))

    for y in LABELS:
        single = sorted(g for g in labels if g not in assigned and labels[g] == y)
        rng.shuffle(single)
        slots = [s for s in SPLITS for _ in range(remaining[s][y])]
        assigned.update(zip(single, slots, strict=True))
    return assigned


def random_control(labels: dict[str, str], main: dict[str, str],
                   *, seed: int = SEED) -> dict[str, str]:
    """D1 只打乱 train/dev 归属，不改变类别配额，绝不纳入 holdout。"""
    rng = Random(seed)
    control = {}
    for y in LABELS:
        ids = sorted(g for g in labels if labels[g] == y and main[g] in ("train", "dev"))
        n_dev = sum(main[g] == "dev" for g in ids)
        rng.shuffle(ids)
        for i, g in enumerate(ids):
            control[g] = "dev" if i < n_dev else "train"
    return control


def check_splits(labels, fingerprints, groups, main, control, test_ids):
    """失败时不保存。额外按原始指纹检查，防止分组实现错误被自行掩盖。"""
    ids = set(labels)
    if not ids or any(set(m) != ids for m in (fingerprints, groups, main)):
        raise ValueError("划分缺少样本或包含未知编号")
    if ids.intersection(test_ids) or not set(labels.values()) <= set(LABELS):
        raise ValueError("划分混入测试样本或非法标签")
    if set(main.values()) != set(SPLITS):
        raise ValueError("集合名称非法或存在空集合")
    owners = {}
    for g, s in main.items():
        for key in enumerate((*fingerprints[g], groups[g])):
            if owners.setdefault(key, s) != s:
                raise ValueError("主划分中存在跨集合重复组或相同指纹")
    pool = {g for g in ids if main[g] != "holdout"}
    if set(control) != pool:
        raise ValueError("D1 范围必须严格等于主划分的训练和开发集")
    if Counter((control[g], labels[g]) for g in pool) != Counter((main[g], labels[g]) for g in pool):
        raise ValueError("D1 与主划分各集合的类别配额不一致")


def leakage(split, groups, fingerprints):
    """按开发集样本计数，多个重复条件可同时命中，不相加。"""
    train = [g for g in split if split[g] == "train"]
    dev = [g for g in split if split[g] == "dev"]
    keys = {"group": groups, **{
        field: {g: getattr(fingerprints[g], field) for g in split}
        for field in Fingerprint._fields
    }}
    result = {"dev": len(dev)}
    for name, values in keys.items():
        known = {values[g] for g in train}
        result[name] = sum(values[g] in known for g in dev)
    return result


def source_digest(labels, fingerprints):
    """对有标签的训练输入做整体摘要，独立于路径和清单行序。"""
    digest = sha256()
    for g in sorted(labels):
        digest.update(f"{g},{labels[g]}\n".encode("ascii"))
        for value in fingerprints[g]:
            digest.update(value)
    return digest.hexdigest()


def manifest_bytes(split, groups) -> bytes:
    lines = [f"{g},{groups[g]},{split[g]}\n" for g in sorted(split)]
    return ("guid,group_id,split\n" + "".join(lines)).encode("ascii")


def load_groups(part: str, *, d1: bool = False, allow_holdout: bool = False,
                directory: Path = MANIFEST_DIR, lock_path: Path = LOCK_PATH) -> dict[str, str]:
    """校验清单后按原序返回 guid 到组号的映射，沿用留出集访问限制。"""
    if part not in SPLITS or (part == "holdout" and (d1 or not allow_holdout)):
        raise ValueError("无效或未开放的划分")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    name = "d1_random.csv" if d1 else "grouped.csv"
    raw = (directory / name).read_bytes()
    if sha256(raw).hexdigest() != lock["sha256"][name]:
        raise ValueError(f"{name} 校验失败，不能继续使用")
    rows = csv.DictReader(raw.decode("ascii").splitlines())
    groups = {}
    for row in rows:
        if row["split"] == part:
            if row["guid"] in groups:
                raise ValueError("划分中有重复编号")
            groups[row["guid"]] = row["group_id"]
    return groups


def load_ids(part: str, *, d1: bool = False, allow_holdout: bool = False,
             directory: Path = MANIFEST_DIR, lock_path: Path = LOCK_PATH) -> list[str]:
    """按已发布的摘要校验清单。留出集仅在最终独立评估时显式开启。"""
    return list(load_groups(part, d1=d1, allow_holdout=allow_holdout,
                            directory=directory, lock_path=lock_path))
