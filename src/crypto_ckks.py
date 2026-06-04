"""
CKKS 同态加密核心模块：使用 TenSEAL 库实现近似同态加密。

与 Paillier（加法同态、逐元素加密）不同，CKKS 提供：
  - 向量批量加密：一个密文可容纳多个浮点数（slot_count = poly_modulus_degree / 2）
  - 密文-密文加法（element-wise）
  - 密文-明文标量乘法
  - 密文-密文乘法（本实验未使用）

CKKS 是近似加密方案，解密结果与明文存在可控的微小误差。
"""

import numpy as np
import torch
import tenseal as ts

from src.crypto import flatten_state_dict, rebuild_state_dict

# ---- CKKS 默认参数 ----
POLY_MODULUS_DEGREE = 8192              # 多项式模度（安全性 + 槽位数）
COEFF_MOD_BIT_SIZES = [60, 40, 40, 60]    # 系数模量链
GLOBAL_SCALE = 2 ** 40                  # 全局缩放因子（控制精度）


def generate_ckks_context(poly_modulus_degree=None, coeff_mod_bit_sizes=None):
    """生成 CKKS 加密上下文（含公钥、私钥和 Galois 密钥）。

    Args:
        poly_modulus_degree: 多项式模度，决定安全性和槽位数
        coeff_mod_bit_sizes: 各层系数模量的比特大小

    Returns:
        ts.Context: TenSEAL CKKS 上下文对象
    """
    poly_mod = poly_modulus_degree or POLY_MODULUS_DEGREE
    coeff_bits = coeff_mod_bit_sizes or COEFF_MOD_BIT_SIZES

    ctx = ts.context(ts.SCHEME_TYPE.CKKS,
                     poly_modulus_degree=poly_mod,
                     coeff_mod_bit_sizes=coeff_bits)
    ctx.global_scale = GLOBAL_SCALE
    ctx.generate_galois_keys()
    return ctx


def get_slot_count(poly_modulus_degree=None):
    """返回每个 CKKS 密文可容纳的浮点数数量。"""
    return (poly_modulus_degree or POLY_MODULUS_DEGREE) // 2


# ---------- 加密 / 解密 ----------

def encrypt_vector(context, flat_vector, slot_count=None):
    """将一维 numpy 向量分块加密为 CKKS 密文。

    当向量长度超过 slot_count 时，自动分为多个密文块。

    Args:
        context: CKKS 上下文
        flat_vector: 一维 numpy 数组
        slot_count: 每个密文的槽位数

    Returns:
        list[ts.CKKSVector]: 密文块列表
    """
    if slot_count is None:
        slot_count = get_slot_count()

    data = flat_vector.tolist()
    chunks = []
    for i in range(0, len(data), slot_count):
        chunks.append(ts.ckks_vector(context, data[i:i + slot_count]))
    return chunks


def decrypt_vector(encrypted_chunks):
    """将密文块列表解密为一维 numpy 数组。"""
    result = []
    for chunk in encrypted_chunks:
        result.extend(chunk.decrypt())
    return np.array(result, dtype=np.float64)


# ---------- 高层封装 ----------

def encrypt_state_dict(context, state_dict, slot_count=None):
    """加密模型参数 state_dict。

    Returns:
        (encrypted_chunks, shapes): 密文块列表 + 各层 shape 字典
    """
    flat, shapes = flatten_state_dict(state_dict)
    chunks = encrypt_vector(context, flat, slot_count)
    return chunks, shapes


def decrypt_to_state_dict(encrypted_chunks, shapes):
    """解密密文块并重建模型 state_dict。"""
    total_params = sum(int(np.prod(s)) for s in shapes.values())
    flat = decrypt_vector(encrypted_chunks)[:total_params]
    return rebuild_state_dict(flat, shapes)


# ---------- 密文同态运算（服务器端使用） ----------

def homomorphic_weighted_sum(encrypted_weights, client_sizes):
    """密文 FedAvg 加权平均: E(W_global) = sum_i (|D_i|/|D|) * E(W_i)

    利用 CKKS 的标量乘法和加法同态性，在密文域完成加权平均。
    服务器无需私钥即可执行此运算。

    Args:
        encrypted_weights: 各客户端的密文块列表
            [[chunk0, chunk1, ...], [chunk0, chunk1, ...], ...]
        client_sizes: 各客户端训练集样本数

    Returns:
        list[ts.CKKSVector]: 聚合后的密文块列表
    """
    total = sum(client_sizes)
    n_chunks = len(encrypted_weights[0])

    aggregated = []
    for ci in range(n_chunks):
        acc = encrypted_weights[0][ci] * (client_sizes[0] / total)
        for cid in range(1, len(encrypted_weights)):
            acc = acc + encrypted_weights[cid][ci] * (client_sizes[cid] / total)
        aggregated.append(acc)

    return aggregated
