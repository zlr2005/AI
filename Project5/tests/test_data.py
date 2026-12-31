"""合成样本测试，不访问课程数据，也不生成正式预测。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from scripts.audit_data import audit, inspect, markdown, text_stats
from src.data import PROJECT, TEST_FILE, TRAIN_FILE, load_manifests, parse_rows, validate_submission


class ManifestTests(unittest.TestCase):
    def test_order_bom_and_leading_zero(self):
        data = b"\xef\xbb\xbfguid,tag\r\n9,null\r\n003,null\r\n"
        self.assertEqual(parse_rows(data, test=True), [("9", None), ("003", None)])

    def test_bad_header_or_empty_manifest(self):
        for data in (b"", b"guid,tag\n", b"id,tag\n1,null", b"guid,tag,x\n1,null,0"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_rows(data, test=True)

    def test_malformed_rows(self):
        for row in (b"1,positive", b"1,NULL", b"1,", b",null", b"0,null,0",
                    b" ,null", b"../9,null", b"1,null\n1,null", b"1,null\n\n"):
            with self.subTest(row=row), self.assertRaises(ValueError):
                parse_rows(b"guid,tag\n" + row, test=True)
        for bad in (b"null", b"Positive", b"", b"neutral "):
            with self.assertRaises(ValueError):
                parse_rows(b"guid,tag\n1," + bad, test=False)

    def test_only_replace_null(self):
        for eol in (b"\r\n", b"\n", b"\r"):
            for final in (b"", eol):
                template = eol.join([b"guid,tag", b"8,null", b"02,null", b"51,null"]) + final
                valid = eol.join([b"guid,tag", b"8,positive", b"02,neutral", b"51,negative"]) + final
                validate_submission(template, valid)

    def test_reject_other_changes(self):
        template = b"guid,tag\n9,null\n1,null\n"
        valid = b"guid,tag\n9,neutral\n1,negative\n"
        for candidate in (template, valid.replace(b"neutral", b"null"),
                          valid.replace(b"negative", b"Negative"),
                          valid.replace(b"guid", b"id"), valid.replace(b"9,", b"1,"),
                          valid.replace(b"\n", b"\r\n"), valid.strip(), valid + b"2,positive\n",
                          b"guid,tag\n9,neutral\n", b"guid,tag\n1,negative\n9,neutral\n"):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                validate_submission(template, candidate)

    def test_full_size_synthetic_template(self):
        # 用逆序合成编号验证 511 条逐行对应；不读取或填写老师的测试文件。
        template = b"guid,tag\n" + b"".join(
            f"{i},null\n".encode() for i in range(511, 0, -1)
        )
        candidate = template.replace(b",null", b",neutral")
        validate_submission(template, candidate)
        with self.assertRaises(ValueError):
            validate_submission(template, candidate.replace(b"256,neutral", b"256,null"))


class AuditTests(unittest.TestCase):
    def setUp(self):
        # 即使系统临时目录指向项目缓存，合成数据也须满足外部数据路径约束。
        temp = TemporaryDirectory(dir=PROJECT.parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        (self.root / TRAIN_FILE).write_bytes(
            b"guid,tag\n3,negative\n1,positive\n2,neutral\n4,negative\n"
        )
        (self.root / TEST_FILE).write_bytes(b"guid,tag\n7,null\n")
        for i, text, color in [
            (3, " same ", "red"), (1, "same", "blue"),
            (2, "conflict", "green"), (4, "conflict", "green"),
            (7, "same", "blue"), (11, "unused", "blue"),
        ]:
            (self.data / f"{i}.txt").write_bytes(text.encode())
            Image.new("RGB", (8, 4), color).save(self.data / f"{i}.jpg")

    def test_read_only_summary_and_training_scope(self):
        before = {f: f.read_bytes() for f in self.root.rglob("*") if f.is_file()}
        s = audit(self.root)
        self.assertEqual(s, audit(self.root, workers=1))
        self.assertEqual((s["train"], s["test"], s["extra"]), (4, 1, 1))
        self.assertEqual((s["text_groups"], s["text_rows"]), (2, 4))
        self.assertEqual((s["pixels_groups"], s["file_groups"]), (1, 1))
        self.assertEqual((s["mixed_groups"], s["contrast_groups"], s["contrast_pairs"]), (2, 1, 1))
        self.assertEqual((s["conflict_groups"], s["negative+neutral"]), (1, 1))
        self.assertIn("| negative + neutral | 1 |", markdown(s))
        self.assertNotIn("same", markdown(s))
        self.assertEqual(before, {f: f.read_bytes() for f in self.root.rglob("*") if f.is_file()})

    def test_guid_overlap(self):
        (self.root / TEST_FILE).write_bytes(b"guid,tag\n1,null")
        with self.assertRaisesRegex(ValueError, "重复 guid"):
            load_manifests(self.root)

    def test_empty_and_undecodable_text(self):
        for bad in (b"   \n", b"\xff"):
            (self.data / "7.txt").write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "7.txt"):
                audit(self.root)

    def test_encoding_fallback(self):
        (self.data / "7.txt").write_bytes("示例".encode("gb18030"))
        train, test = load_manifests(self.root)
        self.assertEqual([sample.guid for sample in train], ["3", "1", "2", "4"])
        self.assertEqual(test[0].read_text(), ("示例", "gb18030"))
        self.assertEqual(audit(self.root)["test_gb18030"], 1)

    def test_missing_and_orphan_files(self):
        (self.data / "7.jpg").unlink()
        with self.assertRaisesRegex(ValueError, "缺图片 1"):
            audit(self.root)
        (self.data / "7.txt").unlink()
        with self.assertRaisesRegex(ValueError, "缺文本 1"):
            audit(self.root)

    def test_broken_image(self):
        (self.data / "1.jpg").write_bytes(b"not an image")
        with self.assertRaisesRegex(ValueError, "1.jpg"):
            audit(self.root)

    def test_same_pixels_different_file_bytes(self):
        src = self.data / "2.jpg"
        (self.data / "4.jpg").write_bytes(src.read_bytes() + b"trailing comment")
        s = audit(self.root)
        self.assertEqual((s["file_groups"], s["pixels_groups"], s["conflict_groups"]), (0, 1, 1))

    def test_orientation_correction(self):
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (8, 4), "blue").save(self.data / "1.jpg", exif=exif)
        train, _ = load_manifests(self.root)
        with train[1].read_image() as rgb:
            self.assertEqual(rgb.size, (4, 8))
        self.assertIsNotNone(inspect(train[1])[1])

    def test_hashtag_rules(self):
        s = text_stats("RT @name #GoodDay https://example.org")
        self.assertEqual((s["empty_drop"], s["empty_keep"], s["restored"]), (1, 0, 1))
        s = text_stats("RT @name #")
        self.assertEqual((s["hash_empty"], s["restored"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
