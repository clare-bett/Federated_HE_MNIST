"""
评估指标工具：无损性验证、通信开销测量、耗时统计与绘图。
"""

import pickle
import time
from pathlib import Path

import numpy as np
import torch


# ============================================================
# 1. 无损性验证
# ============================================================

def verify_lossless(plain_sd: dict[str, torch.Tensor],
                    decrypted_sd: dict[str, torch.Tensor]) -> dict:
    """逐层对比明文聚合与密文聚合解密后的权重差异。

    Returns:
        {
            "per_layer": {layer_name: {"max_diff": float, "mean_diff": float}},
            "overall_max_diff": float,
            "overall_mean_diff": float,
            "is_lossless": bool,   # overall_max_diff < 1e-4
        }
    """
    per_layer = {}
    all_max = []
    all_mean = []

    for key in plain_sd:
        diff = (plain_sd[key].double() - decrypted_sd[key].double()).abs()
        max_d = diff.max().item()
        mean_d = diff.mean().item()
        per_layer[key] = {"max_diff": max_d, "mean_diff": mean_d}
        all_max.append(max_d)
        all_mean.append(mean_d)

    overall_max = max(all_max)
    overall_mean = float(np.mean(all_mean))

    return {
        "per_layer": per_layer,
        "overall_max_diff": overall_max,
        "overall_mean_diff": overall_mean,
        "is_lossless": overall_max < 1e-4,
    }


def print_lossless_report(result: dict, label: str = ""):
    """打印无损性验证报告。"""
    tag = f" [{label}]" if label else ""
    print(f"\n  --- Lossless Verification{tag} ---")
    print(f"  {'Layer':<15s}  {'Max Diff':>12s}  {'Mean Diff':>12s}")
    print(f"  {'-----':<15s}  {'--------':>12s}  {'---------':>12s}")
    for key, v in result["per_layer"].items():
        print(f"  {key:<15s}  {v['max_diff']:12.2e}  {v['mean_diff']:12.2e}")
    print(f"  {'OVERALL':<15s}  {result['overall_max_diff']:12.2e}  "
          f"{result['overall_mean_diff']:12.2e}")
    status = "PASS (lossless)" if result["is_lossless"] else "FAIL"
    print(f"  Verdict: {status}")


# ============================================================
# 2. 通信开销测量
# ============================================================

def measure_size(obj) -> int:
    """返回对象序列化后的字节数。

    自动检测 TenSEAL 密文对象并使用其 serialize() 方法，
    其他对象使用 pickle。
    """
    if isinstance(obj, list) and obj and _is_tenseal(obj[0]):
        return sum(len(c.serialize()) for c in obj)
    if _is_tenseal(obj):
        return len(obj.serialize())
    return len(pickle.dumps(obj))


def _is_tenseal(obj) -> bool:
    """检查对象是否为 TenSEAL 密文（延迟导入避免硬依赖）。"""
    try:
        import tenseal as ts
        return isinstance(obj, (ts.CKKSVector, ts.BFVVector, ts.CKKSTensor, ts.BFVTensor))
    except ImportError:
        return False


def format_size(nbytes: int) -> str:
    if nbytes < 1024:
        return f"{nbytes} B"
    elif nbytes < 1024 * 1024:
        return f"{nbytes / 1024:.1f} KB"
    else:
        return f"{nbytes / 1024 / 1024:.2f} MB"


def measure_communication_overhead(state_dict: dict,
                                   encrypted_list: list) -> dict:
    """测量明文参数与密文参数的序列化大小对比。

    Returns:
        {"plaintext_bytes": int, "encrypted_bytes": int,
         "expansion_ratio": float, "per_param_plain": float,
         "per_param_enc": float}
    """
    plain_bytes = measure_size(state_dict)
    enc_bytes = measure_size(encrypted_list)
    n_params = sum(v.numel() for v in state_dict.values())

    return {
        "plaintext_bytes": plain_bytes,
        "encrypted_bytes": enc_bytes,
        "expansion_ratio": enc_bytes / plain_bytes if plain_bytes > 0 else 0,
        "per_param_plain": plain_bytes / n_params,
        "per_param_enc": enc_bytes / n_params,
        "num_params": n_params,
    }


def print_comm_report(result: dict, label: str = ""):
    tag = f" [{label}]" if label else ""
    print(f"\n  --- Communication Overhead{tag} ---")
    print(f"  Params: {result['num_params']}")
    print(f"  Plaintext: {format_size(result['plaintext_bytes'])} "
          f"({result['per_param_plain']:.1f} B/param)")
    print(f"  Encrypted: {format_size(result['encrypted_bytes'])} "
          f"({result['per_param_enc']:.1f} B/param)")
    print(f"  Expansion: {result['expansion_ratio']:.1f}x")


# ============================================================
# 3. 耗时统计
# ============================================================

class Timer:
    """简易计时器，手动记录各阶段耗时。"""

    def __init__(self):
        self._phases: dict[str, list[float]] = {}

    def record(self, phase: str, elapsed: float):
        if phase not in self._phases:
            self._phases[phase] = []
        self._phases[phase].append(elapsed)

    def summary(self) -> dict[str, dict]:
        """返回各阶段的 {mean, total, min, max, count}。"""
        out = {}
        for phase, times in self._phases.items():
            out[phase] = {
                "mean": float(np.mean(times)),
                "total": float(np.sum(times)),
                "min": float(np.min(times)),
                "max": float(np.max(times)),
                "count": len(times),
            }
        return out


def print_timing_summary(summary: dict, label: str = ""):
    tag = f" [{label}]" if label else ""
    print(f"\n  --- Timing Summary{tag} ---")
    print(f"  {'Phase':<15s}  {'Total':>8s}  {'Mean':>8s}  {'Min':>8s}  {'Max':>8s}  {'Rounds':>6s}")
    print(f"  {'-----':<15s}  {'-----':>8s}  {'----':>8s}  {'---':>8s}  {'---':>8s}  {'------':>6s}")
    for phase, s in summary.items():
        print(f"  {phase:<15s}  {s['total']:7.2f}s  {s['mean']:7.2f}s  "
              f"{s['min']:7.2f}s  {s['max']:7.2f}s  {s['count']:6d}")


# ============================================================
# 4. 绘图
# ============================================================

def _save_fig(fig, filename: str, out_dir: str = "."):
    out_path = Path(out_dir) / filename
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    print(f"  Saved: {out_path}")


def plot_accuracy_comparison(plain_accs: list[float],
                             enc_records: dict[str, list[float]],
                             out_dir: str = "."):
    """绘制明文 vs 各加密方案的准确率收敛曲线。

    Args:
        plain_accs: 明文每轮准确率
        enc_records: {label: [每轮准确率]}，按插入顺序绘制
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    rounds = range(1, len(plain_accs) + 1)
    ax.plot(rounds, plain_accs, "ko-", markersize=4, label="Plaintext")

    palette = ["tab:blue", "tab:red", "tab:green", "tab:orange"]
    for i, (label, accs) in enumerate(enc_records.items()):
        ax.plot(rounds, accs, "o-", markersize=4,
                color=palette[i % len(palette)], label=f"Encrypted {label}")

    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Accuracy: Plaintext vs Encrypted FedAvg")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    _save_fig(fig, "accuracy_comparison.png", out_dir)
    plt.close(fig)


def plot_time_breakdown(timing_records: dict[str, dict], out_dir: str = "."):
    """绘制各加密方案下各阶段平均耗时堆叠柱状图。

    Args:
        timing_records: {label: {phase: {mean, total, ...}}}
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scheme_labels = list(timing_records.keys())
    phases = ["train_time", "enc_time", "agg_time", "dec_time"]
    phase_labels = ["Train", "Encrypt", "Aggregate", "Decrypt"]
    colors = ["#4CAF50", "#2196F3", "#FF9800", "#F44336"]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(scheme_labels))
    width = 0.5
    bottom = np.zeros(len(scheme_labels))

    for phase, plabel, color in zip(phases, phase_labels, colors):
        vals = [timing_records[s].get(phase, {"mean": 0})["mean"]
                for s in scheme_labels]
        ax.bar(x, vals, width, bottom=bottom, label=plabel, color=color)
        bottom += np.array(vals)

    ax.set_xticks(x)
    ax.set_xticklabels(scheme_labels)
    ax.set_ylabel("Time per round (s)")
    ax.set_title("Per-Round Time Breakdown by Encryption Scheme")
    ax.legend(loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)
    _save_fig(fig, "time_breakdown.png", out_dir)
    plt.close(fig)


def plot_communication_overhead(comm_records: dict[str, dict],
                                plain_size: int, out_dir: str = "."):
    """绘制明文 vs 各加密方案的通信开销柱状图。

    Args:
        comm_records: {label: {plaintext_bytes, encrypted_bytes, ...}}
        plain_size: 明文序列化字节数
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scheme_labels = list(comm_records.keys())
    labels = ["Plaintext"] + scheme_labels
    sizes_kb = [plain_size / 1024]
    for s in scheme_labels:
        sizes_kb.append(comm_records[s]["encrypted_bytes"] / 1024)

    fig, ax = plt.subplots(figsize=(7, 5))
    palette = ["#4CAF50"] + ["#2196F3", "#F44336", "#FF9800"][:len(scheme_labels)]
    bars = ax.bar(labels, sizes_kb, color=palette)
    for bar, size in zip(bars, sizes_kb):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{size:.1f} KB", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Serialized Size (KB)")
    ax.set_title("Communication Overhead: Plaintext vs Encrypted")
    ax.grid(True, axis="y", alpha=0.3)
    _save_fig(fig, "communication_overhead.png", out_dir)
    plt.close(fig)
