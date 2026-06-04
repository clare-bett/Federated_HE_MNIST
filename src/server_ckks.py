"""
联邦学习服务器（CKKS 版）：明文 FedAvg + CKKS 密文盲算聚合。

与原始 Paillier 版 server.py 的区别仅在 encrypted_aggregate 调用，
明文聚合和评估逻辑完全相同。
"""

import torch
import torch.nn as nn

from src.crypto_ckks import homomorphic_weighted_sum


class FLServerCKKS:
    """联邦聚合服务器，支持明文和 CKKS 密文两种聚合模式。"""

    def __init__(self, model: nn.Module):
        self.global_model = model

    # ---- 明文聚合 ----

    def get_global_weights(self) -> dict[str, torch.Tensor]:
        return {k: v.clone().cpu() for k, v in self.global_model.state_dict().items()}

    def aggregate(self, client_weights: list[dict[str, torch.Tensor]],
                  client_sizes: list[int]) -> dict[str, torch.Tensor]:
        """明文 FedAvg 加权平均聚合。"""
        total_samples = sum(client_sizes)
        avg_state = {}

        for key in client_weights[0]:
            weighted_sum = torch.zeros_like(client_weights[0][key], dtype=torch.float32)
            for i, w in enumerate(client_weights):
                weight = client_sizes[i] / total_samples
                weighted_sum += weight * w[key].float()
            avg_state[key] = weighted_sum.to(client_weights[0][key].dtype)

        self.global_model.load_state_dict(avg_state)
        return avg_state

    # ---- CKKS 密文盲算聚合 ----

    def encrypted_aggregate(self, encrypted_weights, client_sizes):
        """CKKS 密文 FedAvg 盲算聚合。

        服务器在没有私钥、对明文权重一无所知的前提下，
        利用 CKKS 同态性完成加权平均：
          E(W_global) = sum_i (|D_i|/|D|) * E(W_i)

        Args:
            encrypted_weights: 各客户端加密后的密文块列表
            client_sizes: 各客户端训练集样本数

        Returns:
            聚合后的密文块列表（服务器无法解密）
        """
        return homomorphic_weighted_sum(encrypted_weights, client_sizes)

    # ---- 评估 ----

    def evaluate(self, test_loader, device="cpu") -> tuple[float, float]:
        """在测试集上评估全局模型的准确率和平均损失。"""
        self.global_model.to(device)
        self.global_model.eval()
        criterion = nn.CrossEntropyLoss()

        correct = 0
        total = 0
        total_loss = 0.0

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = self.global_model(images)
                total_loss += criterion(outputs, labels).item() * labels.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        accuracy = correct / total
        avg_loss = total_loss / total
        return accuracy, avg_loss
