"""下载 CIFAR-10，并验证数据可正常读取"""

from pathlib import Path

import torchvision.datasets as datasets
import torchvision.transforms as transforms


def main():
    # 使用脚本所在目录，避免从其他目录运行时下载到错误位置
    data_dir = Path(__file__).resolve().parent / "data"
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    trainset = datasets.CIFAR10(
        root=str(data_dir), train=True, download=True, transform=transform
    )
    testset = datasets.CIFAR10(
        root=str(data_dir), train=False, download=True, transform=transform
    )
    assert len(trainset) == 50000 and len(testset) == 10000
    img, label = trainset[0]
    assert tuple(img.shape) == (3, 32, 32)
    print("Data directory:", data_dir)
    print("Training images:", len(trainset))
    print("Test images:", len(testset))
    print("Image shape:", img.shape)
    print("First label:", label)
    print("Classes:", trainset.classes)


if __name__ == "__main__":
    main()
