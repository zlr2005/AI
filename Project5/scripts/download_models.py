"""下载固定修订版的权重和配置。只使用 Hub 已保存的登录状态，不将凭据写入项目。"""

import argparse
import json
from hashlib import sha1, sha256
from pathlib import Path

from huggingface_hub import hf_hub_download

from src.data import PROJECT

CONFIG = PROJECT / "configs" / "baselines.json"
MODELS = PROJECT / ".cache" / "models"


def verify(path: Path, expected: str) -> None:
    """LFS 使用文件 SHA-256，普通文件使用仓库发布的 Git blob ID。"""
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path.name}，请运行 python -m scripts.download_models")
    if len(expected) == 64:
        digest = sha256()
    else:
        digest = sha1(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path.name} 校验失败，请核对模型版本和文件完整性")


def model_dir(spec: dict, *, download: bool = False) -> Path:
    folder = MODELS / spec["repo"].split("/")[-1]
    for name, expected in spec["files"].items():
        if download and not (folder / name).is_file():
            hf_hub_download(repo_id=spec["repo"], revision=spec["revision"],
                            filename=name, local_dir=folder)
        verify(folder / name, expected)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--clip-tokenizer", action="store_true", help="同时准备阶段 08 的 CLIP 分词器")
    parser.add_argument("--encoders", action="store_true", help="同时准备阶段 11 四个编码器")
    parser.add_argument("--blip", action="store_true", help="准备阶段 12 图片描述模型")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if args.clip_tokenizer:
        gating = json.loads((PROJECT / "configs/gating.json").read_text(encoding="utf-8"))
        config["image"]["files"].update(gating["tokenizer_files"])
    for mode in ("text", "image"):
        model_dir(config[mode], download=not args.verify_only)
        print(mode, config[mode]["repo"], config[mode]["revision"], "OK")
    if args.encoders:
        specs = json.loads((PROJECT / "configs/encoders.json").read_text(encoding="utf-8"))
        for name, spec in specs["models"].items():
            model_dir(spec, download=not args.verify_only)
            print(name, spec["repo"], spec["revision"], "OK")
    if args.blip:
        spec = json.loads((PROJECT / "configs/auxiliary.json").read_text(encoding="utf-8"))["blip"]
        model_dir(spec, download=not args.verify_only)
        print(spec["repo"], spec["revision"], "OK")
