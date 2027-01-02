"""检查 Python、可选的 NVIDIA 设备和仓库外的数据路径，不读取样本内容。"""

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT.parent / "project5数据" / "project5"


def gpu_info() -> str:
    command = shutil.which("nvidia-smi")
    if not command:
        return "未找到 nvidia-smi，可在 CPU 上执行本阶段检查"
    try:
        info = subprocess.run(
            [command, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, errors="replace", check=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "设备查询失败，不影响本阶段检查"
    return info.stdout.strip() or "未检测到 NVIDIA 设备"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA, help="外部数据根目录")
    parser.add_argument("--require-data", action="store_true", help="缺少数据时返回非零退出码")
    parser.add_argument("--require-cuda", action="store_true", help="执行一次 PyTorch CUDA 运算")
    args = parser.parse_args()
    print(f"Python {platform.python_version()} | {platform.system()} {platform.release()}")
    if sys.version_info < (3, 11):
        print("需要 Python 3.11 或更高版本")
        return 1
    try:
        import PIL
        from PIL import Image
    except (ImportError, OSError):
        print("Pillow 未安装或无法加载，请在虚拟环境中安装 requirements.txt")
        return 1
    print(f"Pillow {PIL.__version__} | JPEG: {Image.registered_extensions().get('.jpg')}")
    print("NVIDIA:", gpu_info())
    if args.require_cuda:
        try:
            import torch
            import transformers
            if not torch.cuda.is_available():
                print("当前 PyTorch 无法使用 CUDA")
                return 1
            x = torch.eye(2, device="cuda")
            if not torch.equal(x @ x, x):
                print("CUDA 矩阵运算检查失败")
                return 1
            print(f"torch {torch.__version__} | CUDA {torch.version.cuda} | "
                  f"{torch.cuda.get_device_name()} | transformers {transformers.__version__}")
        except (ImportError, OSError, RuntimeError) as exc:
            print("GPU 环境检查失败", exc)
            return 1
    data = args.data_dir.expanduser().resolve()
    if data.is_relative_to(ROOT):
        print("数据路径位于项目内，请通过 --data-dir 指定仓库外的目录")
        return 1
    missing = [name for name in ("train.txt", "test_without_label.txt")
               if not (data / name).is_file()]
    if not (data / "data").is_dir():
        missing.append("data/")
    if missing:
        print("缺少外部数据项:", ", ".join(missing))
        return 1 if args.require_data else 0
    print("外部数据目录检查通过，未读取样本内容")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
