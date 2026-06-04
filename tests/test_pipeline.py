"""
明文联邦训练端到端测试。

模拟 3 个 Non-IID 客户端进行多轮 FedAvg 聚合，
记录并打印全局模型在测试集上的准确率收敛曲线。
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import config
from src.models import LightCNN, validate_param_count
from src.dataset import build_client_loaders, build_test_loader
from src.client import FLClient
from src.server import FLServer


def run_plaintext_fedavg(num_rounds: int = None) -> list[float]:
    """运行明文 FedAvg 联邦训练，返回每轮准确率列表。"""
    rounds = num_rounds or config.NUM_ROUNDS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    # 1. 验证模型参数量
    global_model = LightCNN()
    validate_param_count(global_model)
    print()

    # 2. 构建 Non-IID 数据
    print("构建 Non-IID 数据划分:")
    client_loaders = build_client_loaders()
    test_loader = build_test_loader()
    print(f"测试集样本数: {len(test_loader.dataset)}\n")

    # 3. 初始化服务器和客户端
    server = FLServer(global_model)
    clients = []
    for cid in range(config.NUM_CLIENTS):
        model = LightCNN()
        client = FLClient(cid, model, client_loaders[cid])
        clients.append(client)

    # 4. 联邦训练循环
    accuracies = []
    print(f"开始明文 FedAvg 联邦训练 ({rounds} 轮)")
    print("-" * 55)

    for rnd in range(1, rounds + 1):
        # 分发全局权重到各客户端
        global_weights = server.get_global_weights()
        for client in clients:
            client.set_weights(global_weights)

        # 各客户端本地训练
        all_weights = []
        all_sizes = []
        for client in clients:
            w = client.local_train()
            all_weights.append(w)
            all_sizes.append(len(client.train_loader.dataset))

        # 服务器聚合
        server.aggregate(all_weights, all_sizes)

        # 评估全局模型
        acc, loss = server.evaluate(test_loader, device=device)
        accuracies.append(acc)
        print(f"Round {rnd:3d}/{rounds} | Loss: {loss:.4f} | Accuracy: {acc:.4f} ({int(acc * 10000) / 100:.2f}%)")

    print("-" * 55)
    print(f"最终准确率: {accuracies[-1]:.4f}")
    return accuracies


def plot_convergence(accuracies: list[float]):
    """绘制准确率收敛曲线。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib 未安装，跳过绘图")
        return

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(accuracies) + 1), accuracies, "bo-", markersize=5)
    plt.xlabel("Communication Round")
    plt.ylabel("Test Accuracy")
    plt.title("Plaintext FedAvg Convergence (Non-IID, 3 Clients)")
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "convergence_curve.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"收敛曲线已保存: {out_path}")


if __name__ == "__main__":
    accs = run_plaintext_fedavg(num_rounds=10)
    plot_convergence(accs)
