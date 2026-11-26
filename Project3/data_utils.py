import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def dataset(root, train, augmentation="none"):
    steps = []
    # 随机变换仅用于训练子集，验证与测试共享确定性预处理
    if augmentation in ("crop", "both"):
        steps.append(transforms.RandomCrop(32, padding=4, padding_mode="reflect"))
    if augmentation in ("flip", "both"):
        steps.append(transforms.RandomHorizontalFlip(p=0.5))
    steps.extend([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    return datasets.CIFAR10(root=str(root), train=train, download=False,
                            transform=transforms.Compose(steps))


def stratified_split(labels, seed, quick):
    rng = np.random.default_rng(seed)
    train, val = [], []
    for cls in range(10):
        ids = rng.permutation(np.flatnonzero(np.asarray(labels) == cls))
        val.extend(ids[:10 if quick else 500])
        train.extend(ids[500:540] if quick else ids[500:])
    return np.sort(train), np.sort(val)


def loader(data, indices, batch, shuffle, seed, workers, device):
    return DataLoader(Subset(data, indices.tolist()), batch_size=batch, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=workers,
                      pin_memory=device.type == "cuda", persistent_workers=workers > 0)
