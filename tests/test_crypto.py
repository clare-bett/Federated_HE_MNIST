"""
crypto.py 单元测试：验证 Tensor 展平/重组、Paillier 加解密无损性、同态运算正确性。

Windows 注意：使用 ProcessPoolExecutor 需要此 if __name__ == '__main__' 保护。
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from phe import paillier

from src.models import LightCNN
from src.crypto import (
    flatten_state_dict,
    rebuild_state_dict,
    encrypt_vector,
    decrypt_vector,
    encrypt_state_dict,
    decrypt_to_state_dict,
    homomorphic_weighted_sum,
)

KEY_LENGTH = 512
N_WORKERS = 4


def run_all_tests():
    print("=" * 60)
    print("crypto.py unit tests (multiprocess encryption)")
    print("=" * 60)

    # ======== Test 1: flatten / rebuild ========
    print("\n[Test 1] flatten_state_dict / rebuild_state_dict")
    model = LightCNN()
    original_sd = {k: v.clone() for k, v in model.state_dict().items()}

    flat, shapes = flatten_state_dict(model.state_dict())
    print(f"  flattened length: {flat.shape[0]} (expected: 8510)")
    assert flat.shape[0] == 8510, f"wrong length: {flat.shape[0]}"
    print(f"  shapes: {shapes}")

    rebuilt_sd = rebuild_state_dict(flat, shapes)
    for key in original_sd:
        diff = (original_sd[key] - rebuilt_sd[key]).abs().max().item()
        assert diff == 0.0, f"layer {key} mismatch: {diff}"
    print("  all layers identical after flatten+rebuild [PASS]")

    # ======== Test 2: model load ========
    print("\n[Test 2] rebuilt state_dict loads correctly")
    model2 = LightCNN()
    dummy = torch.randn(4, 1, 28, 28)
    out1 = model(dummy)
    model2.load_state_dict(rebuilt_sd)
    out2 = model2(dummy)
    diff = (out1 - out2).abs().max().item()
    print(f"  forward output max diff: {diff}")
    assert diff < 1e-6, f"model output mismatch: {diff}"
    print("  model forward pass consistent [PASS]")

    # ======== Test 3: encrypt/decrypt small array ========
    print("\n[Test 3] Paillier encrypt/decrypt precision")
    pub, priv = paillier.generate_paillier_keypair(n_length=KEY_LENGTH)
    test_vec = np.array([3.14159265, -0.00123, 0.0, 255.99, -100.5, 1e-4])
    enc = encrypt_vector(pub, test_vec)
    dec = decrypt_vector(priv, enc)
    max_diff = np.max(np.abs(test_vec - dec))
    print(f"  original: {test_vec}")
    print(f"  decrypted: {dec}")
    print(f"  max diff: {max_diff:.2e}")
    assert max_diff < 1e-10, f"precision loss: {max_diff}"
    print("  encrypt/decrypt lossless [PASS]")

    # ======== Test 4: full state_dict encrypt/decrypt (multiprocess) ========
    print(f"\n[Test 4] state_dict encrypt/decrypt (key={KEY_LENGTH}bit, workers={N_WORKERS})")
    model3 = LightCNN()
    original_sd3 = {k: v.clone() for k, v in model3.state_dict().items()}

    t0 = time.time()
    encrypted, shapes_enc = encrypt_state_dict(pub, model3.state_dict(), n_workers=N_WORKERS)
    t_enc = time.time() - t0
    print(f"  encrypt {flat.shape[0]} params ({N_WORKERS} procs): {t_enc:.2f}s")

    t0 = time.time()
    decrypted_sd = decrypt_to_state_dict(priv, encrypted, shapes_enc, n_workers=N_WORKERS)
    t_dec = time.time() - t0
    print(f"  decrypt ({N_WORKERS} procs): {t_dec:.2f}s")

    max_param_diff = 0.0
    for key in original_sd3:
        diff = (original_sd3[key].double() - decrypted_sd[key].double()).abs().max().item()
        max_param_diff = max(max_param_diff, diff)
    print(f"  max param diff: {max_param_diff:.2e}")
    assert max_param_diff < 1e-6, f"param diff too large: {max_param_diff}"
    print("  multiprocess encrypt/decrypt lossless [PASS]")

    # ======== Test 5: inference consistency ========
    print("\n[Test 5] inference after decrypt")
    model4 = LightCNN()
    model4.load_state_dict(decrypted_sd)
    out_orig = model3(dummy)
    out_dec = model4(dummy)
    infer_diff = (out_orig - out_dec).abs().max().item()
    print(f"  forward output max diff: {infer_diff:.6f}")
    assert infer_diff < 0.01, f"inference diff too large: {infer_diff}"
    print("  inference consistent after decrypt [PASS]")

    # ======== Test 6: homomorphic add & scalar mul ========
    print("\n[Test 6] homomorphic add & scalar mul")
    a, b = 5.0, 3.0
    enc_a = pub.encrypt(a)
    enc_b = pub.encrypt(b)
    sum_dec = priv.decrypt(enc_a + enc_b)
    assert abs(sum_dec - (a + b)) < 1e-10, f"add error: {sum_dec} != {a+b}"
    print(f"  E({a}) + E({b}) = D = {sum_dec}  [PASS]")

    c = 0.25
    mul_dec = priv.decrypt(enc_a * c)
    assert abs(mul_dec - a * c) < 1e-10, f"mul error: {mul_dec} != {a*c}"
    print(f"  E({a}) * {c} = D = {mul_dec}  [PASS]")

    # ======== Test 7: homomorphic FedAvg ========
    print("\n[Test 7] homomorphic FedAvg weighted sum")
    np.random.seed(42)
    n_clients = 3
    client_sizes = [24754, 17181, 18065]
    total = sum(client_sizes)

    client_params_plain = [np.random.randn(5) for _ in range(n_clients)]
    client_params_enc = [[pub.encrypt(float(v)) for v in p] for p in client_params_plain]

    plain_avg = np.zeros(5)
    for i in range(n_clients):
        plain_avg += (client_sizes[i] / total) * client_params_plain[i]

    enc_avg = homomorphic_weighted_sum(client_params_enc, client_sizes)
    dec_avg = np.array([priv.decrypt(e) for e in enc_avg])

    fedavg_diff = np.max(np.abs(plain_avg - dec_avg))
    print(f"  plain avg: {plain_avg}")
    print(f"  enc   avg: {dec_avg}")
    print(f"  max diff: {fedavg_diff:.2e}")
    assert fedavg_diff < 1e-8, f"FedAvg diff too large: {fedavg_diff}"
    print("  homomorphic FedAvg matches plaintext [PASS]")

    # ======== Summary ========
    print("\n" + "=" * 60)
    print("ALL TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
