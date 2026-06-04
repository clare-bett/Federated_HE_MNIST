"""
主程序入口：CKKS 同态加密联邦学习仿真。

流程与 main.py（Paillier 版）完全相同，但加密方案替换为 CKKS：
  生成上下文 → 多轮联邦训练
  每轮：分发全局模型 → 客户端本地训练 → CKKS 加密上传 →
        服务器密文盲聚合 → 下发密文 → 客户端解密更新 → 评估

同时运行明文 FedAvg 作为对照，验证 CKKS 密文聚合的近似无损性。
"""

import time
import os

import numpy as np
import torch

import config
from src.models import LightCNN, validate_param_count
from src.dataset import build_client_loaders, build_test_loader
from src.client_ckks import FLClientCKKS
from src.server_ckks import FLServerCKKS
from src.crypto_ckks import (
    generate_ckks_context, get_slot_count,
    POLY_MODULUS_DEGREE, COEFF_MOD_BIT_SIZES, GLOBAL_SCALE,
)
from utils.metrics import (
    verify_lossless, print_lossless_report,
    measure_communication_overhead, print_comm_report,
    Timer, print_timing_summary,
)


def _print_header():
    print("=" * 65)
    print("  Federated Learning + CKKS HE - MNIST")
    print(f"  {config.NUM_CLIENTS} clients, {config.NUM_ROUNDS} rounds")
    print(f"  CKKS params: poly_mod={POLY_MODULUS_DEGREE}, "
          f"coeff_mod={COEFF_MOD_BIT_SIZES}")
    print(f"  Global scale: 2^{int(np.log2(GLOBAL_SCALE))}, "
          f"slots/ciphertext: {get_slot_count()}")
    print("=" * 65)


def _build_clients(loaders) -> list[FLClientCKKS]:
    clients = []
    for cid in range(config.NUM_CLIENTS):
        model = LightCNN()
        clients.append(FLClientCKKS(cid, model, loaders[cid]))
    return clients


def run_plaintext_fedavg(test_loader) -> list[dict]:
    """明文 FedAvg 联邦训练，返回每轮记录。"""
    print("\n[1] Plaintext FedAvg")
    print("-" * 65)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    global_model = LightCNN()
    server = FLServerCKKS(global_model)
    clients = _build_clients(build_client_loaders())

    records = []
    for rnd in range(1, config.NUM_ROUNDS + 1):
        t0 = time.time()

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


def run_ckks_fedavg(test_loader) -> list[dict]:
    """CKKS 密文 FedAvg 联邦训练，返回每轮记录（含分阶段耗时）。"""
    print(f"\n[2] CKKS Encrypted FedAvg  "
          f"(poly_mod={POLY_MODULUS_DEGREE}, scale=2^{int(np.log2(GLOBAL_SCALE))})")
    print("-" * 65)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 生成 CKKS 上下文（含公钥、私钥、Galois 密钥）
    print("  Generating CKKS context ...", end=" ", flush=True)
    t0 = time.time()
    context = generate_ckks_context()
    slot_count = get_slot_count()
    print(f"done ({time.time() - t0:.2f}s, {slot_count} slots/ciphertext)")

    global_model = LightCNN()
    server = FLServerCKKS(global_model)
    clients = _build_clients(build_client_loaders())

    records = []
    timer = Timer()

    for rnd in range(1, config.NUM_ROUNDS + 1):
        t_round = time.time()

        # ---- Step 1: 分发全局权重 (明文下发) ----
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

        # ---- Step 3: 客户端 CKKS 加密上传 ----
        t_enc = time.time()
        encrypted_all = []
        shapes = None
        for c in clients:
            enc, shp = c.encrypt_weights(context, slot_count)
            encrypted_all.append(enc)
            shapes = shp
        enc_time = time.time() - t_enc

        # ---- Step 4: 服务器密文盲算聚合 (无私钥) ----
        t_agg = time.time()
        aggregated_enc = server.encrypted_aggregate(encrypted_all, client_sizes)
        agg_time = time.time() - t_agg

        # ---- Step 5: 客户端解密 + 更新本地模型 ----
        t_dec = time.time()
        for c in clients:
            c.decrypt_and_update(aggregated_enc, shapes)
        dec_time = time.time() - t_dec

        # ---- Step 6: 用第一个客户端的解密结果更新服务器全局模型并评估 ----
        server.global_model.load_state_dict(clients[0].model.state_dict())
        acc, loss = server.evaluate(test_loader, device=device)

        round_time = time.time() - t_round

        timer.record("train_time", train_time)
        timer.record("enc_time", enc_time)
        timer.record("agg_time", agg_time)
        timer.record("dec_time", dec_time)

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

    # 计时汇总
    timing_summary = timer.summary()
    print_timing_summary(timing_summary, label="CKKS")

    # 通信开销
    comm = measure_communication_overhead(plain_weights[0], encrypted_all[0])
    print_comm_report(comm, label="CKKS")

    return records


def print_comparison(plain_records, ckks_records):
    """打印明文 vs CKKS 准确率对照表。"""
    print("\n" + "=" * 65)
    print("  Accuracy Comparison: Plaintext vs CKKS Encrypted")
    print("-" * 65)
    print(f"  {'Round':>5s}  {'Plain Acc':>10s}  {'CKKS Acc':>10s}  {'Diff':>10s}")
    print(f"  {'-----':>5s}  {'---------':>10s}  {'--------':>10s}  {'----':>10s}")

    for p, e in zip(plain_records, ckks_records):
        diff = abs(p["acc"] - e["acc"])
        print(f"  {p['round']:5d}  {p['acc']:10.4f}  {e['acc']:10.4f}  {diff:10.6f}")

    final_diff = abs(plain_records[-1]["acc"] - ckks_records[-1]["acc"])
    print("-" * 65)
    print(f"  Final accuracy diff: {final_diff:.6f}")
    if final_diff < 0.01:
        print("  [PASS] CKKS aggregation is near-lossless (diff < 0.01)")
    else:
        print("  [NOTE] Accuracy diff exists (CKKS is approximate HE)")


def main():
    _print_header()

    # 验证模型参数量
    validate_param_count(LightCNN())

    # 构建测试集
    test_loader = build_test_loader()
    print(f"Test set: {len(test_loader.dataset)} samples")

    # 明文 FedAvg
    plain_records = run_plaintext_fedavg(test_loader)

    # CKKS 密文 FedAvg
    ckks_records = run_ckks_fedavg(test_loader)

    # 对照比较
    print_comparison(plain_records, ckks_records)


if __name__ == "__main__":
    main()
