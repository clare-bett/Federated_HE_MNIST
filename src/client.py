"""
联邦学习客户端：本地训练 + 明文/密文权重上传下载。
"""

import copy
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from src.crypto import encrypt_state_dict, decrypt_to_state_dict


class FLClient:
    def __init__(self, client_id: int, model: nn.Module, train_loader: DataLoader):
        self.client_id = client_id
        self.model = model
        self.train_loader = train_loader
        self.device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def local_train(self) -> dict[str, torch.Tensor]:
        """执行本地训练，返回训练后的模型参数。"""
        self.model.train()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=config.LR)
        criterion = nn.CrossEntropyLoss()

        for _ in range(config.LOCAL_EPOCHS):
            for images, labels in self.train_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        weights = copy.deepcopy(self.model.state_dict())
        for k in weights:
            weights[k] = weights[k].cpu()
        return weights

    def set_weights(self, state_dict: dict[str, torch.Tensor]):
        """从全局模型下载明文权重到本地模型。"""
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)

    # ---- 密文操作 ----

    def encrypt_weights(self, public_key, n_workers: int = None) -> tuple[list, dict]:
        """将本地模型参数加密上传（多线程加速）。

        Returns:
            (encrypted_flat, shapes)  密文列表 + 各层 shape 字典
        """
        return encrypt_state_dict(public_key, self.model.state_dict(), n_workers)

    def decrypt_and_update(self, private_key, encrypted: list, shapes: dict,
                           n_workers: int = None):
        """下载服务器聚合后的密文，解密并更新本地模型（多线程加速）。"""
        state_dict = decrypt_to_state_dict(private_key, encrypted, shapes, n_workers)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
