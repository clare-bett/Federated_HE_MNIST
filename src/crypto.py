"""
密码学核心：Paillier 加解密、Tensor 展平/重组。

加密/解密使用 ProcessPoolExecutor 多进程并行，绕过 GIL 获得真实多核加速。
（实测 8 进程 ~5x 加速）

Windows 注意：ProcessPoolExecutor 在 spawn 子进程时会重新导入主脚本，
调用方脚本必须使用 if __name__ == '__main__' 保护顶层代码。
"""

import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

from phe import paillier
import numpy as np
import torch

import config


def generate_keypair(key_length: int = None):
    n_length = key_length or config.KEY_LENGTH
    public_key, private_key = paillier.generate_paillier_keypair(n_length=n_length)
    return public_key, private_key


# ---------- 展平 / 重组 ----------

def flatten_state_dict(state_dict: dict) -> tuple[np.ndarray, dict[str, tuple]]:
    shapes = {}
    parts = []
    for key in sorted(state_dict.keys()):
        t = state_dict[key]
        shapes[key] = tuple(t.shape)
        parts.append(t.detach().cpu().numpy().astype(np.float64).ravel())
    return np.concatenate(parts), shapes


def rebuild_state_dict(flat_array: np.ndarray,
                       shapes: dict[str, tuple]) -> dict[str, torch.Tensor]:
    state_dict = {}
    offset = 0
    for key in sorted(shapes.keys()):
        shape = shapes[key]
        size = int(np.prod(shape))
        state_dict[key] = torch.from_numpy(
            flat_array[offset:offset + size].reshape(shape).astype(np.float32)
        )
        offset += size
    return state_dict


# ---------- 多进程加密 / 解密 ----------

def _get_workers(n_workers: int = None) -> int:
    return n_workers or getattr(config, "NUM_WORKERS", None) or min(os.cpu_count() or 1, 16)


def _is_subprocess() -> bool:
    """检测当前是否运行在 spawn 子进程中，防止递归创建进程池。"""
    return mp.current_process().name != "MainProcess"


def _chunk_list(data, n_chunks: int):
    n = len(data)
    chunk_size = math.ceil(n / n_chunks)
    for i in range(0, n, chunk_size):
        yield data[i:i + chunk_size]


# --- Worker functions (module-level, for Windows spawn pickling) ---

def _enc_worker(args):
    pub_key, values = args
    return [pub_key.encrypt(float(v)) for v in values]


def _dec_worker(args):
    priv_key, encrypted = args
    return [priv_key.decrypt(e) for e in encrypted]


def encrypt_vector(public_key, vec: np.ndarray, n_workers: int = None) -> list:
    """用 Paillier 公钥逐元素加密，多进程并行。"""
    workers = _get_workers(n_workers)
    n = len(vec)

    if workers <= 1 or n <= 256 or _is_subprocess():
        return [public_key.encrypt(float(v)) for v in vec]

    chunks = list(_chunk_list(vec, workers))
    args_list = [(public_key, c) for c in chunks]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_enc_worker, args_list))

    return [e for sub in results for e in sub]


def decrypt_vector(private_key, encrypted: list, n_workers: int = None) -> np.ndarray:
    """用 Paillier 私钥批量解密，多进程并行。"""
    workers = _get_workers(n_workers)
    n = len(encrypted)

    if workers <= 1 or n <= 256 or _is_subprocess():
        return np.array([private_key.decrypt(e) for e in encrypted], dtype=np.float64)

    chunks = list(_chunk_list(encrypted, workers))
    args_list = [(private_key, c) for c in chunks]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_dec_worker, args_list))

    return np.concatenate([np.array(r, dtype=np.float64) for r in results])


# ---------- 高层封装 ----------

def encrypt_state_dict(public_key, state_dict: dict, n_workers: int = None) -> tuple[list, dict]:
    flat, shapes = flatten_state_dict(state_dict)
    encrypted = encrypt_vector(public_key, flat, n_workers)
    return encrypted, shapes


def decrypt_to_state_dict(private_key, encrypted: list,
                          shapes: dict, n_workers: int = None) -> dict[str, torch.Tensor]:
    flat = decrypt_vector(private_key, encrypted, n_workers)
    return rebuild_state_dict(flat, shapes)


# ---------- 密文同态运算（服务器端使用） ----------

def homomorphic_weighted_sum(encrypted_weights: list[list],
                             client_sizes: list[int]) -> list:
    """密文 FedAvg 加权平均: E(W_global) = sum_i (|D_i|/|D|) * E(W_i)"""
    total = sum(client_sizes)
    n_params = len(encrypted_weights[0])
    aggregated = [None] * n_params

    for i in range(n_params):
        weighted_sum = encrypted_weights[0][i] * (client_sizes[0] / total)
        for cid in range(1, len(encrypted_weights)):
            weighted_sum += encrypted_weights[cid][i] * (client_sizes[cid] / total)
        aggregated[i] = weighted_sum

    return aggregated
