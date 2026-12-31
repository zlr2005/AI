"""用合成指纹验证跨模态连通性、划分复现和本地锁定。"""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.make_splits import save
from src.data import LABELS, Fingerprint
from src.splits import (
    check_splits, connected_groups, grouped_split, leakage, load_ids, manifest_bytes,
    random_control, source_digest,
)


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.labels = {f"{i:03d}": LABELS[i % 3] for i in range(100)}
        self.fp = {g: Fingerprint(*(f"{field}-{g}".encode() for field in range(3)))
                   for g in self.labels}
        # A 与 B 同文，B 与 C 同像素，D 与 E 同文件。
        self.fp["001"] = self.fp["001"]._replace(text=self.fp["000"].text)
        self.fp["002"] = self.fp["002"]._replace(pixels=self.fp["001"].pixels)
        self.fp["004"] = self.fp["004"]._replace(file=self.fp["003"].file)
        self.groups = connected_groups(self.fp)
        self.main = grouped_split(self.labels, self.groups)
        self.control = random_control(self.labels, self.main)

    def check(self, *, test_ids=(), groups=None, main=None, control=None):
        check_splits(self.labels, self.fp, groups or self.groups, main or self.main,
                     control or self.control, test_ids)

    def test_transitive_grouping(self):
        self.assertEqual(len(set(self.groups.values())), 97)
        self.assertEqual(self.groups["002"], "000")
        self.assertEqual(self.groups["004"], "003")
        self.assertNotEqual(self.groups["004"], self.groups["002"])
        self.assertEqual(len({self.main[k] for k in ("000", "001", "002")}), 1)
        self.assertEqual(self.main["003"], self.main["004"])

    def test_reproducible_after_reordering(self):
        labels = dict(reversed(self.labels.items()))
        fp = dict(reversed(self.fp.items()))
        self.assertEqual(connected_groups(fp), self.groups)
        self.assertEqual(grouped_split(labels, self.groups), self.main)
        self.assertEqual(random_control(labels, self.main), self.control)
        self.assertEqual(source_digest(labels, fp), source_digest(self.labels, self.fp))
        self.assertNotEqual(source_digest({**labels, "000": "negative"}, fp),
                            source_digest(self.labels, self.fp))
        self.assertNotEqual(grouped_split(labels, self.groups, seed=123), self.main)

    def test_matched_control_never_uses_holdout(self):
        self.check()
        self.assertEqual(Counter(self.main.values()), {"train": 70, "dev": 15, "holdout": 15})
        self.assertEqual(len(self.control), 85)
        self.assertFalse({g for g, part in self.main.items() if part == "holdout"} & self.control.keys())
        for part in ("train", "dev"):
            def counts(split):
                return Counter(self.labels[g] for g in split if split[g] == part)
            self.assertEqual(counts(self.main), counts(self.control))
        self.assertEqual(leakage(self.main, self.groups, self.fp)["group"], 0)

    def test_indirect_overlap_counted_once(self):
        overlap = leakage({"000": "train", "001": "dev", "002": "dev"}, self.groups, self.fp)
        self.assertEqual(overlap, {"dev": 2, "group": 2, "text": 1, "file": 0, "pixels": 0})

    def test_reject_contamination(self):
        with self.assertRaises(ValueError):
            self.check(test_ids={"002"})
        with self.assertRaises(ValueError):
            self.check(control=dict(self.main))
        altered = dict(self.control)
        altered[next(iter(altered))] = "holdout"
        with self.assertRaises(ValueError):
            self.check(control=altered)
        with self.assertRaises(ValueError):
            grouped_split({**self.labels, "002": None}, self.groups)

    def test_catches_broken_groups_by_raw_fingerprint(self):
        wrong = {g: g for g in self.labels}
        broken = {**self.main, "000": "dev", "001": "train"}
        with self.assertRaisesRegex(ValueError, "跨集合"):
            self.check(groups=wrong, main=broken)

    def test_infeasible_group_cannot_be_split(self):
        with self.assertRaises(ValueError):
            grouped_split(self.labels, {g: "same" for g in self.labels})

    def test_lock_and_holdout_guard(self):
        files = {"grouped.csv": manifest_bytes(self.main, self.groups),
                 "d1_random.csv": manifest_bytes(self.control, self.groups)}
        lock = {"sha256": {k: sha256(v).hexdigest() for k, v in files.items()}}
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / "lock.json"
            opts = {"directory": folder, "lock_path": path}
            save(lock, files, **opts)
            save(lock, files, **opts)
            self.assertEqual(set(load_ids("train", **opts)),
                             {g for g, s in self.main.items() if s == "train"})
            self.assertEqual(len(load_ids("dev", d1=True, **opts)), 15)
            with self.assertRaises(ValueError):
                load_ids("holdout", **opts)
            with self.assertRaises(ValueError):
                load_ids("holdout", allow_holdout=True, d1=True, **opts)
            self.assertEqual(len(load_ids("holdout", allow_holdout=True, **opts)), 15)
            with self.assertRaises(ValueError):
                save({**lock, "seed": 123}, files, **opts)
            csv = folder / "grouped.csv"
            csv.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                load_ids("dev", **opts)
            with self.assertRaises(ValueError):
                save(lock, files, **opts)
            self.assertEqual(csv.read_bytes(), b"modified")
