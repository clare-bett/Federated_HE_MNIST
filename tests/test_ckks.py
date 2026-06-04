"""
CKKS 同态加密单元测试：验证 CKKS 加解密、同态运算和 FedAvg 正确性。

Windows 注意：CKKS 使用 TenSEAL（C++ 后端），无需多进程，
但此脚本仍使用 if __name__ == '__main__' 保护以保持一致性。
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.models import LightCNN
from src.crypto_ckks import (
    generate_ckks_context, get_slot_count,
    encrypt_vector, decrypt_vector,
    encrypt_state_dict, decrypt_to_state_dict,
    homomorphic_weighted_sum,
)


def run_all_tests():
    print("=" * 60)
    print("crypto_ckks.py unit tests (CKKS via TenSEAL)")
    print("=" * 60)

    # 生成 CKKS 上下文
    print("\n[Setup] Generating CKKS context ...")
    context = generate_ckks_context(poly_modulus_degree=8192,
                                    coeff_mod_bit_sizes=[60, 40, 40, 60])
    slot_count = get_slot_count()
    print(f"  Slot count: {slot_count}")

    # ======== Test 1: CKKS encrypt/decrypt small vector ========
    print("\n[Test 1] CKKS encrypt/decrypt small vector")
    test_vec = np.array([3.14159265, -0.00123, 0.0, 255.99, -100.5, 1e-4])
    chunks = encrypt_vector(context, test_vec, slot_count)
    dec = decrypt_vector(chunks)
    max_diff = np.max(np.abs(test_vec - dec))
    print(f"  original:  {test_vec}")
    print(f"  decrypted: {dec}")
    print(f"  max diff: {max_diff:.2e}")
    assert max_diff < 1e-5, f"CKKS precision too low: {max_diff}"
    print("  CKKS encrypt/decrypt precision [PASS]")

    # ======== Test 2: full state_dict encrypt/decrypt ========
    print("\n[Test 2] Full state_dict encrypt/decrypt")
    model = LightCNN()
    original_sd = {k: v.clone() for k, v in model.state_dict().items()}

    t0 = time.time()
    enc_chunks, shapes = encrypt_state_dict(context, model.state_dict(), slot_count)
    t_enc = time.time() - t0
    flat_len = sum(int(np.prod(s)) for s in shapes.values())
    print(f"  encrypted {flat_len} params in {len(enc_chunks)} chunks: {t_enc:.2f}s")

    t0 = time.time()
    decrypted_sd = decrypt_to_state_dict(enc_chunks, shapes)
    t_dec = time.time() - t0
    print(f"  decrypted: {t_dec:.2f}s")

    max_param_diff = 0.0
    for key in original_sd:
        diff = (original_sd[key].double() - decrypted_sd[key].double()).abs().max().item()
        max_param_diff = max(max_param_diff, diff)
    print(f"  max param diff: {max_param_diff:.2e}")
    assert max_param_diff < 1e-4, f"param diff too large: {max_param_diff}"
    print("  state_dict encrypt/decrypt [PASS]")

    # ======== Test 3: inference consistency ========
    print("\n[Test 3] inference after decrypt")
    model2 = LightCNN()
    model2.load_state_dict(decrypted_sd)
    dummy = torch.randn(4, 1, 28, 28)
    out_orig = model(dummy)
    out_dec = model2(dummy)
    infer_diff = (out_orig - out_dec).abs().max().item()
    print(f"  forward output max diff: {infer_diff:.6f}")
    assert infer_diff < 0.01, f"inference diff too large: {infer_diff}"
    print("  inference consistent after decrypt [PASS]")

    # ======== Test 4: homomorphic addition ========
    print("\n[Test 4] CKKS homomorphic addition")
    a = np.array([1.5, 2.0, 3.0, 4.0, 5.0])
    b = np.array([0.5, -1.0, 2.0, -3.0, 1.0])
    enc_a = encrypt_vector(context, a, slot_count)
    enc_b = encrypt_vector(context, b, slot_count)
    enc_sum = [ea + eb for ea, eb in zip(enc_a, enc_b)]
    dec_sum = decrypt_vector(enc_sum)
    expected = a + b
    add_diff = np.max(np.abs(expected - dec_sum))
    print(f"  E(a) + E(b) = {dec_sum}")
    print(f"  expected    = {expected}")
    print(f"  max diff: {add_diff:.2e}")
    assert add_diff < 1e-5, f"add error: {add_diff}"
    print("  homomorphic addition [PASS]")

    # ======== Test 5: homomorphic scalar multiplication ========
    print("\n[Test 5] CKKS scalar multiplication")
    scalar = 0.333
    enc_scaled = [ea * scalar for ea in enc_a]
    dec_scaled = decrypt_vector(enc_scaled)
    expected_scaled = a * scalar
    mul_diff = np.max(np.abs(expected_scaled - dec_scaled))
    print(f"  E(a) * {scalar} = {dec_scaled}")
    print(f"  expected       = {expected_scaled}")
    print(f"  max diff: {mul_diff:.2e}")
    assert mul_diff < 1e-4, f"scalar mul error: {mul_diff}"
    print("  scalar multiplication [PASS]")

    # ======== Test 6: CKKS homomorphic FedAvg ========
    print("\n[Test 6] CKKS homomorphic FedAvg weighted sum")
    np.random.seed(42)
    n_clients = 3
    client_sizes = [24754, 17181, 18065]
    total = sum(client_sizes)

    client_params_plain = [np.random.randn(5) for _ in range(n_clients)]
    client_params_enc = [encrypt_vector(context, p, slot_count)
                         for p in client_params_plain]

    # 明文加权平均
    plain_avg = np.zeros(5)
    for i in range(n_clients):
        plain_avg += (client_sizes[i] / total) * client_params_plain[i]

    # 密文加权平均
    enc_avg = homomorphic_weighted_sum(client_params_enc, client_sizes)
    dec_avg = decrypt_vector(enc_avg)

    fedavg_diff = np.max(np.abs(plain_avg - dec_avg))
    print(f"  plain avg: {plain_avg}")
    print(f"  enc   avg: {dec_avg}")
    print(f"  max diff: {fedavg_diff:.2e}")
    # CKKS 是近似加密，FedAvg 涉及多次运算，误差稍大但仍可控
    assert fedavg_diff < 1e-3, f"FedAvg diff too large: {fedavg_diff}"
    print("  CKKS homomorphic FedAvg [PASS]")

    # ======== Summary ========
    print("\n" + "=" * 60)
    print("ALL CKKS TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
