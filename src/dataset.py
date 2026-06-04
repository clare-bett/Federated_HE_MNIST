"""
数据处理：实现 Non-IID 数据划分与 DataLoader 构建。

将 MNIST 训练集按标签不均匀地分发给各客户端：
  Client 0 → 数字 0~3
  Client 1 → 数字 4~6
  Client 2 → 数字 7~9
"""

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import config


def _get_mnist(train: bool) -> datasets.MNIST:
    """加载 MNIST 数据集（自动下载）。"""
    return datasets.MNIST(
        root="./data",
        train=train,
        download=True,
        transform=transforms.ToTensor(),
    )


def _split_by_labels(dataset, label_ranges: dict[int, list[int]]) -> list[Subset]:
    """按标签范围将 dataset 划分为多个子集。

    Args:
        dataset: 完整数据集（需有 targets 属性）
        label_ranges: {client_id: [label0, label1, ...]}
    """
    targets = dataset.targets
    subsets = []
    for cid in sorted(label_ranges.keys()):
        labels = label_ranges[cid]
        mask = torch.zeros_like(targets, dtype=torch.bool)
        for lbl in labels:
            mask |= (targets == lbl)
        indices = mask.nonzero(as_tuple=True)[0]
        subsets.append(Subset(dataset, indices.tolist()))
    return subsets


def build_client_loaders(batch_size: int = None) -> list[DataLoader]:
    """为每个客户端构建 Non-IID DataLoader。"""
    bs = batch_size or config.BATCH_SIZE
    train_ds = _get_mnist(train=True)
    subsets = _split_by_labels(train_ds, config.CLIENT_LABEL_SPLIT)

    loaders = []
    for i, subset in enumerate(subsets):
        labels = config.CLIENT_LABEL_SPLIT[i]
        print(f"  Client {i}: 标签 {labels}, 样本数 {len(subset)}")
        loaders.append(DataLoader(subset, batch_size=bs, shuffle=True))

    return loaders


def build_test_loader(batch_size: int = None) -> DataLoader:
    """构建全局测试集 DataLoader。"""
    bs = batch_size or config.BATCH_SIZE
    test_ds = _get_mnist(train=False)
    return DataLoader(test_ds, batch_size=bs, shuffle=False)
