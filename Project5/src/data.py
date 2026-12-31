"""实验五的只读数据接口。始终保留清单中的 guid 字符串和行序。"""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from typing import NamedTuple

from PIL import Image, ImageOps


LABELS = ("positive", "neutral", "negative")
TRAIN_FILE = "train.txt"
TEST_FILE = "test_without_label.txt"
PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT.parent / "project5数据" / "project5"


class Fingerprint(NamedTuple):
    text: bytes
    file: bytes
    pixels: bytes


@dataclass(frozen=True)
class Sample:
    guid: str
    tag: str | None
    text_path: Path
    image_path: Path

    def read_text(self) -> tuple[str, str]:
        raw = self.text_path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
            encoding = "utf-8"
        except UnicodeDecodeError:
            try:
                text = raw.decode("gb18030")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{self.text_path.name} 无法严格解码") from exc
            encoding = "gb18030"
        if not text.strip():
            raise ValueError(f"{self.text_path.name} 文本为空")
        return text.strip(), encoding

    def read_image(self, raw: bytes | None = None) -> Image.Image:
        """传入已读取的文件字节可避免审计时重复读盘。返回独立的 RGB 图像。"""
        source = self.image_path if raw is None else BytesIO(raw)
        try:
            with Image.open(source) as image:
                image.load()
                return ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError(f"{self.image_path.name} 图像解码失败") from exc


def inspect_sample(sample: Sample) -> tuple[str, str, Fingerprint | None]:
    """审计与分组共用同一指纹口径。测试图片只解码，不生成分组依据。"""
    text, encoding = sample.read_text()
    raw = sample.image_path.read_bytes()
    with sample.read_image(raw) as rgb:
        if sample.tag is None:
            return text, encoding, None
        pixels = sha256(f"{rgb.width}x{rgb.height}:".encode("ascii"))
        pixels.update(rgb.tobytes())
        fp = Fingerprint(sha256(text.encode("utf-8")).digest(),
                         sha256(raw).digest(), pixels.digest())
    return text, encoding, fp


def parse_rows(raw: bytes, *, test: bool) -> list[tuple[str, str | None]]:
    """严格匹配课程清单的两列格式，不自动补空值或排序。"""
    name = TEST_FILE if test else TRAIN_FILE
    rows = raw.decode("utf-8-sig").splitlines()
    if not rows or rows[0] != "guid,tag" or len(rows) == 1:
        raise ValueError(f"{name} 需要 guid,tag 表头和数据行")
    seen = set()
    samples = []
    for line_no, row in enumerate(rows[1:], 2):
        fields = row.split(",")
        where = f"{name} 第 {line_no} 行"
        if len(fields) != 2 or not re.fullmatch(r"[0-9]+", fields[0]):
            raise ValueError(f"{where} 列数或 guid 非法")
        guid, tag = fields
        if guid in seen:
            raise ValueError(f"{where} guid 重复")
        seen.add(guid)
        if (test and tag != "null") or (not test and tag not in LABELS):
            raise ValueError(f"{where} 标签非法，测试集只能为 null，训练集须为三类之一")
        samples.append((guid, None if test else tag))
    return samples


def load_manifests(root: Path) -> tuple[list[Sample], list[Sample]]:
    """返回两个有序列表，未列入清单的图文不会成为训练或测试样本。"""
    root = root.expanduser().resolve()
    if root.is_relative_to(PROJECT):
        raise ValueError("请使用 Project5 目录之外的数据路径")
    data = root / "data"
    if not data.is_dir():
        raise ValueError("缺少 data 目录")

    def read(name: str) -> list[Sample]:
        rows = parse_rows((root / name).read_bytes(), test=name == TEST_FILE)
        return [Sample(g, tag, data / f"{g}.txt", data / f"{g}.jpg") for g, tag in rows]

    train, test = read(TRAIN_FILE), read(TEST_FILE)
    overlap = {x.guid for x in train} & {x.guid for x in test}
    if overlap:
        raise ValueError(f"训练和测试清单有 {len(overlap)} 个重复 guid")
    return train, test


def validate_submission(template: bytes, candidate: bytes) -> None:
    """仅做格式校验。逐条还原标签后必须与原模板逐字节相同。"""
    parse_rows(template, test=True)
    restored, changed = re.subn(rb"(?<=,)(?:positive|neutral|negative)(?=\r|\n|\Z)",
                                b"null", candidate)
    if restored != template or changed != template.count(b",null"):
        raise ValueError("结果只能把模板的每个 null 替换为 positive、neutral 或 negative")
