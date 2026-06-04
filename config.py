"""
全局配置参数
"""

# ---- 联邦学习 ----
NUM_CLIENTS = 3          # 客户端数量
NUM_ROUNDS = 10          # 联邦训练轮数
LOCAL_EPOCHS = 2         # 每轮客户端本地训练 epoch 数
BATCH_SIZE = 64          # 批大小
LR = 0.01                # 学习率

# ---- Non-IID 数据划分 ----
# 每个客户端分配的数字标签范围
CLIENT_LABEL_SPLIT = {
    0: [0, 1, 2, 3],
    1: [4, 5, 6],
    2: [7, 8, 9],
}

# ---- Paillier 同态加密 ----
KEY_LENGTH = 1024        # 密钥长度 (bit)
PRECISION = 8            # 浮点数编码精度 (小数位数)

# ---- 并行加密 ----
NUM_WORKERS = 8          # 加密/解密线程数（建议设为 CPU 物理核心数）

# ---- 设备 ----
DEVICE = "cuda"          # "cuda" 或 "cpu"
