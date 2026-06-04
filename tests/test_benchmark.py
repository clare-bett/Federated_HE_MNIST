"""
阶段四：控制变量对比实验 + 瓶颈分析。

运行明文 FedAvg 基线，然后依次执行 CKKS 密文 FedAvg、
1024-bit 和 2048-bit Paillier 密文 FedAvg，
记录每阶段耗时、通信开销、无损性验证，并生成对比图表。

使用方法：
  python tests/test_benchmark.py
"""

import sys
import os
import time
import copy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np

import config
from src.models import LightCNN, validate_param_count
from src.dataset import build_client_loaders, build_test_loader
from src.client import FLClient
from src.client_ckks import FLClientCKKS
from src.server import FLServer
from src.server_ckks import FLServerCKKS
from src.crypto import generate_keypair
from src.crypto_ckks import (
    generate_ckks_context, get_slot_count,
    POLY_MODULUS_DEGREE, COEFF_MOD_BIT_SIZES, GLOBAL_SCALE,
)
from utils.metrics import (
    verify_lossless, print_lossless_report,
    measure_communication_overhead, print_comm_report,
    Timer, print_timing_summary,
    plot_accuracy_comparison, plot_time_breakdown, plot_communication_overhead,
)

PAILLIER_KEY_LENGTHS = [1024, 2048]
NUM_ROUNDS = 5
OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 加密方案显示顺序
ENC_LABELS = ["CKKS", "1024-bit", "2048-bit"]


def _build_clients():
    loaders = build_client_loaders()
    return [FLClient(cid, LightCNN(), loaders[cid]) for cid in range(config.NUM_CLIENTS)]


def _build_ckks_clients():
    loaders = build_client_loaders()
    return [FLClientCKKS(cid, LightCNN(), loaders[cid]) for cid in range(config.NUM_CLIENTS)]


# ================================================================
# 1. Plaintext baseline
# ================================================================

def run_plaintext(test_loader):
    """明文 FedAvg 基线。"""
    print("\n" + "=" * 65)
    print("  [Baseline] Plaintext FedAvg")
    print("=" * 65)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    server = FLServer(LightCNN())
    clients = _build_clients()
    timer = Timer()
    records = []

    for rnd in range(1, NUM_ROUNDS + 1):
        t0 = time.time()
        global_w = server.get_global_weights()

        all_w, all_s = [], []
        for c in clients:
            c.set_weights(global_w)
            all_w.append(c.local_train())
            all_s.append(len(c.train_loader.dataset))

        server.aggregate(all_w, all_s)
        train_time = time.time() - t0
        timer.record("train_time", train_time)

        acc, loss = server.evaluate(test_loader, device=device)
        records.append({"round": rnd, "acc": acc, "loss": loss})
        print(f"  Round {rnd:2d} | Acc: {acc:.4f} | Loss: {loss:.4f} | {train_time:.1f}s")

    return records, timer


# ================================================================
# 2. CKKS encrypted FedAvg
# ================================================================

def run_ckks(test_loader):
    """CKKS 密文 FedAvg。"""
    print(f"\n{'=' * 65}")
    print(f"  [CKKS] poly_mod={POLY_MODULUS_DEGREE}, "
          f"coeff_mod={COEFF_MOD_BIT_SIZES}, scale=2^{int(np.log2(GLOBAL_SCALE))}")
    print("=" * 65)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("  Generating CKKS context ...", end=" ", flush=True)
    t0 = time.time()
    context = generate_ckks_context()
    slot_count = get_slot_count()
    print(f"done ({time.time() - t0:.2f}s, {slot_count} slots/ciphertext)")

    server = FLServerCKKS(LightCNN())
    clients = _build_ckks_clients()
    timer = Timer()
    records = []
    comm_result = None

    for rnd in range(1, NUM_ROUNDS + 1):
        global_w = server.get_global_weights()
        for c in clients:
            c.set_weights(global_w)

        # local training
        t0 = time.time()
        all_w, all_s = [], []
        for c in clients:
            all_w.append(c.local_train())
            all_s.append(len(c.train_loader.dataset))
        train_time = time.time() - t0
        timer.record("train_time", train_time)

        # CKKS encrypt
        t0 = time.time()
        encrypted_all, shapes = [], None
        for c in clients:
            enc, shp = c.encrypt_weights(context, slot_count)
            encrypted_all.append(enc)
            shapes = shp
        enc_time = time.time() - t0
        timer.record("enc_time", enc_time)

        if comm_result is None:
            comm_result = measure_communication_overhead(all_w[0], encrypted_all[0])

        # server aggregate
        t0 = time.time()
        agg_enc = server.encrypted_aggregate(encrypted_all, all_s)
        agg_time = time.time() - t0
        timer.record("agg_time", agg_time)

        # decrypt
        t0 = time.time()
        for c in clients:
            c.decrypt_and_update(agg_enc, shapes)
        dec_time = time.time() - t0
        timer.record("dec_time", dec_time)

        # evaluate
        server.global_model.load_state_dict(clients[0].model.state_dict())
        acc, loss = server.evaluate(test_loader, device=device)
        records.append({"round": rnd, "acc": acc, "loss": loss})

        print(f"  Round {rnd:2d} | Acc: {acc:.4f} | "
              f"train={train_time:.1f}s enc={enc_time:.1f}s "
              f"agg={agg_time:.1f}s dec={dec_time:.1f}s")

    # lossless verification (last round)
    plain_agg_sd = copy.deepcopy(all_w[0])
    total = sum(all_s)
    for key in plain_agg_sd:
        weighted = torch.zeros_like(plain_agg_sd[key], dtype=torch.float32)
        for i, w in enumerate(all_w):
            weighted += (all_s[i] / total) * w[key].float()
        plain_agg_sd[key] = weighted.to(plain_agg_sd[key].dtype)

    enc_dec_sd = {k: v.cpu() for k, v in clients[0].model.state_dict().items()}
    lossless = verify_lossless(plain_agg_sd, enc_dec_sd)

    return records, lossless, timer, comm_result


# ================================================================
# 3. Paillier encrypted FedAvg
# ================================================================

def run_encrypted(test_loader, key_length: int):
    """Paillier 密文 FedAvg。"""
    print(f"\n{'=' * 65}")
    print(f"  [Encrypted] key_length={key_length}bit, workers={config.NUM_WORKERS}")
    print("=" * 65)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("  Generating keypair ...", end=" ", flush=True)
    t0 = time.time()
    pub, priv = generate_keypair(key_length)
    print(f"done ({time.time() - t0:.1f}s)")

    server = FLServer(LightCNN())
    clients = _build_clients()
    timer = Timer()
    records = []
    comm_result = None

    for rnd in range(1, NUM_ROUNDS + 1):
        global_w = server.get_global_weights()
        for c in clients:
            c.set_weights(global_w)

        # local training
        t0 = time.time()
        all_w, all_s = [], []
        for c in clients:
            all_w.append(c.local_train())
            all_s.append(len(c.train_loader.dataset))
        train_time = time.time() - t0
        timer.record("train_time", train_time)

        # Paillier encrypt
        t0 = time.time()
        encrypted_all, shapes = [], None
        for c in clients:
            enc, shp = c.encrypt_weights(pub)
            encrypted_all.append(enc)
            shapes = shp
        enc_time = time.time() - t0
        timer.record("enc_time", enc_time)

        if comm_result is None:
            comm_result = measure_communication_overhead(all_w[0], encrypted_all[0])

        # server aggregate
        t0 = time.time()
        agg_enc = server.encrypted_aggregate(encrypted_all, all_s)
        agg_time = time.time() - t0
        timer.record("agg_time", agg_time)

        # decrypt
        t0 = time.time()
        for c in clients:
            c.decrypt_and_update(priv, agg_enc, shapes)
        dec_time = time.time() - t0
        timer.record("dec_time", dec_time)

        # evaluate
        server.global_model.load_state_dict(clients[0].model.state_dict())
        acc, loss = server.evaluate(test_loader, device=device)
        records.append({"round": rnd, "acc": acc, "loss": loss})

        print(f"  Round {rnd:2d} | Acc: {acc:.4f} | "
              f"train={train_time:.1f}s enc={enc_time:.1f}s "
              f"agg={agg_time:.1f}s dec={dec_time:.1f}s")

    # lossless verification (last round)
    plain_agg_sd = copy.deepcopy(all_w[0])
    total = sum(all_s)
    for key in plain_agg_sd:
        weighted = torch.zeros_like(plain_agg_sd[key], dtype=torch.float32)
        for i, w in enumerate(all_w):
            weighted += (all_s[i] / total) * w[key].float()
        plain_agg_sd[key] = weighted.to(plain_agg_sd[key].dtype)

    enc_dec_sd = {k: v.cpu() for k, v in clients[0].model.state_dict().items()}
    lossless = verify_lossless(plain_agg_sd, enc_dec_sd)

    return records, lossless, timer, comm_result


# ================================================================
# Main
# ================================================================

def main():
    print("=" * 65)
    print("  Phase 4: Controlled-Variable Benchmark")
    print(f"  Model: LightCNN (8510 params)")
    print(f"  Clients: {config.NUM_CLIENTS} (Non-IID)")
    print(f"  Rounds per experiment: {NUM_ROUNDS}")
    print(f"  Schemes: Plaintext, CKKS, "
          f"{', '.join(f'{kl}-bit Paillier' for kl in PAILLIER_KEY_LENGTHS)}")
    print(f"  Workers: {config.NUM_WORKERS}")
    print("=" * 65)

    validate_param_count(LightCNN())
    test_loader = build_test_loader()
    print(f"  Test set: {len(test_loader.dataset)} samples")

    # ---- 1. Plaintext baseline ----
    plain_records, plain_timer = run_plaintext(test_loader)
    plain_accs = [r["acc"] for r in plain_records]

    model = LightCNN()
    plain_comm = measure_communication_overhead(
        model.state_dict(), model.state_dict()
    )

    # ---- 2. CKKS ----
    ckks_records, ckks_lossless, ckks_timer, ckks_comm = run_ckks(test_loader)

    # ---- 3. Paillier key lengths ----
    enc_results = {}  # label -> {accs, lossless, timings, comm}

    enc_results["CKKS"] = {
        "accs": [r["acc"] for r in ckks_records],
        "lossless": ckks_lossless,
        "timings": ckks_timer.summary(),
        "comm": ckks_comm,
    }

    for kl in PAILLIER_KEY_LENGTHS:
        label = f"{kl}-bit"
        enc_records, lossless, timer, comm = run_encrypted(test_loader, kl)
        enc_results[label] = {
            "accs": [r["acc"] for r in enc_records],
            "lossless": lossless,
            "timings": timer.summary(),
            "comm": comm,
        }

    # ============================================================
    # Summary reports
    # ============================================================
    print("\n" + "=" * 65)
    print("  BENCHMARK REPORT")
    print("=" * 65)

    # ---- accuracy table ----
    header = f"  {'Round':>5s}  {'Plain':>8s}"
    for label in ENC_LABELS:
        header += f"  {label:>8s}"
    print(f"\n{header}")
    sep = f"  {'-----':>5s}  {'-----':>8s}"
    for _ in ENC_LABELS:
        sep += f"  {'-------':>8s}"
    print(sep)
    for i in range(NUM_ROUNDS):
        line = f"  {i+1:5d}  {plain_accs[i]:8.4f}"
        for label in ENC_LABELS:
            line += f"  {enc_results[label]['accs'][i]:8.4f}"
        print(line)

    # ---- lossless ----
    for label in ENC_LABELS:
        print_lossless_report(enc_results[label]["lossless"], label=label)

    # ---- timing ----
    print_timing_summary(plain_timer.summary(), label="Plaintext")
    for label in ENC_LABELS:
        print_timing_summary(enc_results[label]["timings"], label=label)

    # ---- communication overhead ----
    print(f"\n  --- Communication Overhead ---")
    print(f"  {'Config':<15s}  {'Plain':>10s}  {'Encrypted':>10s}  {'Ratio':>8s}")
    print(f"  {'-------':<15s}  {'-----':>10s}  {'---------':>10s}  {'-----':>8s}")
    plain_bytes = plain_comm["plaintext_bytes"]
    print(f"  {'Plaintext':<15s}  {plain_bytes/1024:9.1f}KB  {'N/A':>10s}  {'1.0x':>8s}")
    for label in ENC_LABELS:
        c = enc_results[label]["comm"]
        print(f"  {label:<15s}  {c['plaintext_bytes']/1024:9.1f}KB  "
              f"{c['encrypted_bytes']/1024:9.1f}KB  {c['expansion_ratio']:7.1f}x")

    # ---- plots ----
    print(f"\n  Generating plots in {OUT_DIR} ...")
    try:
        enc_accs = {label: enc_results[label]["accs"] for label in ENC_LABELS}
        enc_timings = {label: enc_results[label]["timings"] for label in ENC_LABELS}
        enc_comms = {label: enc_results[label]["comm"] for label in ENC_LABELS}

        plot_accuracy_comparison(plain_accs, enc_accs, OUT_DIR)
        plot_time_breakdown(enc_timings, OUT_DIR)
        plot_communication_overhead(enc_comms, plain_bytes, OUT_DIR)
        print("  All plots saved.")
    except Exception as e:
        print(f"  Plot failed: {e}")

    print("\n" + "=" * 65)
    print("  BENCHMARK COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    main()
