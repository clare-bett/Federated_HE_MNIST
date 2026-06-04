"""
主程序入口：完整的全密文联邦学习仿真循环。

流程：密钥生成 → 多轮联邦训练
  每轮：分发全局模型 → 客户端本地训练 → 加密上传 → 服务器密文盲聚合 → 下发密文 → 客户端解密更新 → 评估

同时运行明文 FedAvg 作为对照，验证密文聚合的无损性。
"""

import time
import os
import copy

import torch

import config
from src.models import LightCNN, validate_param_count
from src.dataset import build_client_loaders, build_test_loader
from src.client import FLClient
from src.server import FLServer
from src.crypto import generate_keypair


def _print_header():
    print("=" * 65)
    print("  Federated Learning + Paillier HE - MNIST")
    print(f"  {config.NUM_CLIENTS} clients, {config.NUM_ROUNDS} rounds, "
          f"key_length={config.KEY_LENGTH}bit")
    print(f"  Workers: {config.NUM_WORKERS} threads "
          f"(CPU: {os.cpu_count()} logical cores)")
    print("=" * 65)


def _build_clients(loaders) -> list[FLClient]:
    clients = []
    for cid in range(config.NUM_CLIENTS):
        model = LightCNN()
        clients.append(FLClient(cid, model, loaders[cid]))
    return clients


def run_plaintext_fedavg(test_loader) -> list[dict]:
    """明文 FedAvg 联邦训练，返回每轮记录。"""
    print("\n[1] Plaintext FedAvg")
    print("-" * 65)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    global_model = LightCNN()
    server = FLServer(global_model)
    clients = _build_clients(build_client_loaders())

    records = []
    for rnd in range(1, config.NUM_ROUNDS + 1):
        t0 = time.time()

        # 分发 → 本地训练 → 聚合
        global_w = server.get_global_weights()
        all_w, all_s = [], []
        for c in clients:
            c.set_weights(global_w)
            all_w.append(c.local_train())
            all_s.append(len(c.train_loader.dataset))
        server.aggregate(all_w, all_s)

        acc, loss = server.evaluate(test_loader, device=device)
        elapsed = time.time() - t0
        records.append({"round": rnd, "acc": acc, "loss": loss, "time": elapsed})
        print(f"  Round {rnd:2d}/{config.NUM_ROUNDS} | "
              f"Loss: {loss:.4f} | Acc: {acc:.4f} | {elapsed:.1f}s")

    return records


def run_encrypted_fedavg(test_loader) -> list[dict]:
    """全密文 FedAvg 联邦训练，返回每轮记录（含分阶段耗时）。"""
    print(f"\n[2] Encrypted FedAvg  (key_length={config.KEY_LENGTH}bit)")
    print("-" * 65)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 生成 Paillier 密钥对（客户端持有私钥，服务器仅持有公钥用于盲算）
    print("  Generating Paillier keypair ...", end=" ", flush=True)
    t0 = time.time()
    public_key, private_key = generate_keypair()
    print(f"done ({time.time() - t0:.1f}s)")

    global_model = LightCNN()
    server = FLServer(global_model)
    clients = _build_clients(build_client_loaders())

    records = []
    for rnd in range(1, config.NUM_ROUNDS + 1):
        t_round = time.time()

        # ---- Step 1: 分发全局权重 (明文下发，模拟服务器广播) ----
        global_w = server.get_global_weights()
        for c in clients:
            c.set_weights(global_w)

        # ---- Step 2: 客户端本地训练 ----
        t_train = time.time()
        plain_weights = []
        client_sizes = []
        for c in clients:
            plain_weights.append(c.local_train())
            client_sizes.append(len(c.train_loader.dataset))
        train_time = time.time() - t_train

        # ---- Step 3: 客户端加密上传 ----
        t_enc = time.time()
        encrypted_all = []
        shapes = None
        for c in clients:
            enc, shp = c.encrypt_weights(public_key)
            encrypted_all.append(enc)
            shapes = shp  # shapes 对所有客户端相同
        enc_time = time.time() - t_enc

        # ---- Step 4: 服务器密文盲算聚合 (无私钥) ----
        t_agg = time.time()
        aggregated_enc = server.encrypted_aggregate(encrypted_all, client_sizes)
        agg_time = time.time() - t_agg

        # ---- Step 5: 客户端解密 + 更新本地模型 ----
        t_dec = time.time()
        for c in clients:
            c.decrypt_and_update(private_key, aggregated_enc, shapes)
        dec_time = time.time() - t_dec

        # ---- Step 6: 用第一个客户端的解密结果更新服务器全局模型并评估 ----
        server.global_model.load_state_dict(clients[0].model.state_dict())
        acc, loss = server.evaluate(test_loader, device=device)

        round_time = time.time() - t_round
        rec = {
            "round": rnd, "acc": acc, "loss": loss,
            "train_time": train_time, "enc_time": enc_time,
            "agg_time": agg_time, "dec_time": dec_time,
            "total_time": round_time,
        }
        records.append(rec)

        print(f"  Round {rnd:2d}/{config.NUM_ROUNDS} | "
              f"Loss: {loss:.4f} | Acc: {acc:.4f} | "
              f"train={train_time:.1f}s enc={enc_time:.1f}s "
              f"agg={agg_time:.1f}s dec={dec_time:.1f}s")

    return records


def print_comparison(plain_records, encrypted_records):
    """打印明文 vs 密文准确率对照表。"""
    print("\n" + "=" * 65)
    print("  Accuracy Comparison: Plaintext vs Encrypted")
    print("-" * 65)
    print(f"  {'Round':>5s}  {'Plain Acc':>10s}  {'Enc Acc':>10s}  {'Diff':>10s}")
    print(f"  {'-----':>5s}  {'---------':>10s}  {'-------':>10s}  {'----':>10s}")

    for p, e in zip(plain_records, encrypted_records):
        diff = abs(p["acc"] - e["acc"])
        print(f"  {p['round']:5d}  {p['acc']:10.4f}  {e['acc']:10.4f}  {diff:10.6f}")

    final_diff = abs(plain_records[-1]["acc"] - encrypted_records[-1]["acc"])
    print("-" * 65)
    print(f"  Final accuracy diff: {final_diff:.6f}")
    if final_diff < 0.01:
        print("  [PASS] HE aggregation is lossless (diff < 0.01)")
    else:
        print("  [WARN] Accuracy diff exceeds threshold")


def main():
    _print_header()

    # 验证模型参数量
    validate_param_count(LightCNN())

    # 构建测试集
    test_loader = build_test_loader()
    print(f"Test set: {len(test_loader.dataset)} samples")

    # 明文 FedAvg
    plain_records = run_plaintext_fedavg(test_loader)

    # 密文 FedAvg
    encrypted_records = run_encrypted_fedavg(test_loader)

    # 对照比较
    print_comparison(plain_records, encrypted_records)


if __name__ == "__main__":
    main()
