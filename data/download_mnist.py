"""
MNIST 数据集自动下载与验证脚本
运行方式: python data/download_mnist.py
"""

import sys
import os

import torchvision
import torchvision.transforms as T


def download_and_verify():
    root = os.path.join(os.path.dirname(__file__), ".")

    print("=" * 50)
    print("正在下载/加载 MNIST 数据集 ...")
    print("=" * 50)

    train_ds = torchvision.datasets.MNIST(
        root=root,
        train=True,
        download=True,
        transform=T.ToTensor(),
    )

    test_ds = torchvision.datasets.MNIST(
        root=root,
        train=False,
        download=True,
        transform=T.ToTensor(),
    )

    # 基本验证
    assert len(train_ds) == 60000, f"训练集数量异常: {len(train_ds)}"
    assert len(test_ds) == 10000, f"测试集数量异常: {len(test_ds)}"

    x, y = train_ds[0]
    assert x.shape == (1, 28, 28), f"图像形状异常: {x.shape}"
    assert 0 <= y <= 9, f"标签范围异常: {y}"

    # 像素值范围
    assert x.min() >= 0.0 and x.max() <= 1.0, "像素值不在 [0,1] 范围内"

    print(f"训练集样本数 : {len(train_ds)}")
    print(f"测试集样本数 : {len(test_ds)}")
    print(f"样本形状     : {x.shape}")
    print(f"样本标签     : {y}")
    print(f"像素值范围   : [{x.min():.1f}, {x.max():.1f}]")
    print("=" * 50)
    print("MNIST 数据集下载并验证通过!")
    print("=" * 50)


if __name__ == "__main__":
    download_and_verify()
