"""
联邦学习客户端（CKKS 版）：本地训练 + CKKS 密文上传/下载。

与原始 Paillier 版 client.py 的区别仅在 encrypt/decrypt 调用，
本地训练和权重同步逻辑完全相同。
"""

import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from src.crypto_ckks import encrypt_state_dict, decrypt_to_state_dict, get_slot_count


class FLClientCKKS:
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

    # ---- CKKS 密文操作 ----

    def encrypt_weights(self, context, slot_count=None):
        """用 CKKS 加密本地模型参数，返回 (密文块列表, shapes)。"""
        if slot_count is None:
            slot_count = get_slot_count()
        return encrypt_state_dict(context, self.model.state_dict(), slot_count)

    def decrypt_and_update(self, encrypted_chunks, shapes):
        """解密服务器下发的聚合密文并更新本地模型。"""
        state_dict = decrypt_to_state_dict(encrypted_chunks, shapes)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
