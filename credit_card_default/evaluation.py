"""
模型评估模块 — ROC 曲线、KS 曲线
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

from .config import OUTPUT_DIR


def plot_roc_curve(y_test, results: dict):
    """绘制 ROC 曲线并输出文本表格"""
    print("\n" + "=" * 70)
    print("ROC 曲线")
    print("=" * 70)

    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["steelblue", "coral", "seagreen", "darkorange"]

    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, thresholds = roc_curve(y_test, res["y_prob"])
        auc_val = res["auc"]
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={auc_val:.4f})")

        print(f"\n--- {name} (AUC={auc_val:.4f}) ---")
        print(f"{'Threshold':>10} {'FPR':>8} {'TPR':>8} {'TPR-FPR':>10}")
        print("-" * 40)
        for target_fpr in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
            idx = np.argmin(np.abs(fpr - target_fpr))
            print(f"{thresholds[idx]:>10.4f} {fpr[idx]:>8.4f} {tpr[idx]:>8.4f} {tpr[idx] - fpr[idx]:>10.4f}")

        j_scores = tpr - fpr
        best_idx = np.argmax(j_scores)
        print(f"\n  Youden's J 最佳阈值: {thresholds[best_idx]:.4f}")
        print(f"  此时 TPR={tpr[best_idx]:.4f}, FPR={fpr[best_idx]:.4f}, J={j_scores[best_idx]:.4f}")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="随机分类器")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title("ROC 曲线对比")
    ax.legend(loc="lower right")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_roc_curve.png", dpi=150)
    plt.close()
    print(f"\n[图表已保存] output/04_roc_curve.png")


def _compute_ks(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """计算 KS 统计量"""
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    prob_sorted = y_prob[order]

    n_total = len(y_true)
    n_bad = y_true.sum()
    n_good = n_total - n_bad

    cum_bad = np.cumsum(y_sorted) / n_bad
    cum_good = np.cumsum(1 - y_sorted) / n_good
    ks_values = np.abs(cum_bad - cum_good)
    ks_idx = ks_values.argmax()

    return {
        "ks_max": ks_values.max(),
        "ks_idx": ks_idx,
        "prob_sorted": prob_sorted,
        "cum_bad": cum_bad,
        "cum_good": cum_good,
        "y_sorted": y_sorted,
        "n_total": n_total,
    }


def plot_ks_curve(y_test, results: dict):
    """绘制 KS 曲线并输出十等分表"""
    print("\n" + "=" * 70)
    print("KS 曲线")
    print("=" * 70)

    print("KS统计量 = max|累积违约率 - 累积不违约率|")
    print("  KS < 0.2   → 区分能力差")
    print("  KS 0.2~0.3 → 区分能力一般")
    print("  KS 0.3~0.5 → 区分能力良好")
    print("  KS > 0.5   → 区分能力很强\n")

    best_name = max(results, key=lambda k: results[k]["auc"])
    fig, ax = plt.subplots(figsize=(10, 7))

    for name, res in results.items():
        y_true = np.array(y_test)
        ks = _compute_ks(y_true, res["y_prob"])

        print(f"--- {name} ---")
        print(f"  KS = {ks['ks_max']:.4f}")
        print(f"  最佳切分点: 前 {ks['ks_idx'] + 1}/{ks['n_total']} ({(ks['ks_idx'] + 1) / ks['n_total'] * 100:.1f}%)")
        print(f"  概率阈值: {ks['prob_sorted'][ks['ks_idx']]:.4f}")

        # 十等分表
        _print_ks_decile_table(ks)

        x_pct = np.arange(1, ks["n_total"] + 1) / ks["n_total"] * 100
        lw = 2.5 if name == best_name else 1.2
        ax.plot(x_pct, ks["cum_bad"], lw=lw, label=f"{name} - 累积违约率")
        ax.plot(x_pct, ks["cum_good"], lw=lw, label=f"{name} - 累积不违约率", linestyle="--")

    # 标注最佳模型 KS 最大点
    best_ks = _compute_ks(np.array(y_test), results[best_name]["y_prob"])
    x_pct = np.arange(1, best_ks["n_total"] + 1) / best_ks["n_total"] * 100
    ax.plot(
        [x_pct[best_ks["ks_idx"]], x_pct[best_ks["ks_idx"]]],
        [best_ks["cum_good"][best_ks["ks_idx"]], best_ks["cum_bad"][best_ks["ks_idx"]]],
        "r-", lw=2, label=f"KS={best_ks['ks_max']:.4f}",
    )
    ax.annotate(
        f"KS={best_ks['ks_max']:.4f}",
        xy=(x_pct[best_ks["ks_idx"]], (best_ks["cum_good"][best_ks["ks_idx"]] + best_ks["cum_bad"][best_ks["ks_idx"]]) / 2),
        fontsize=12, fontweight="bold", color="red", ha="center",
    )

    ax.set_xlabel("样本百分比 (按预测概率降序)")
    ax.set_ylabel("累积占比")
    ax.set_title(f"KS 曲线 (最佳模型: {best_name})")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim([0, 100])
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "05_ks_curve.png", dpi=150)
    plt.close()
    print(f"\n[图表已保存] output/05_ks_curve.png")


def _print_ks_decile_table(ks: dict):
    """打印十等分 KS 表"""
    y_sorted = ks["y_sorted"]
    prob_sorted = ks["prob_sorted"]
    cum_bad = ks["cum_bad"]
    cum_good = ks["cum_good"]
    n_total = ks["n_total"]

    print(f"\n  十等分 KS 表:")
    print(f"  {'分位':>6} {'概率下界':>10} {'概率上界':>10} {'违约数':>8} {'不违约数':>8}"
          f" {'累积违约%':>10} {'累积不违约%':>12} {'KS':>8}")
    print("  " + "-" * 78)

    deciles = np.linspace(0, n_total, 11, dtype=int)
    for i in range(10):
        s, e = deciles[i], deciles[i + 1]
        seg_bad = y_sorted[s:e].sum()
        seg_good = (e - s) - seg_bad
        cum_b = cum_bad[e - 1] if e > 0 else 0
        cum_g = cum_good[e - 1] if e > 0 else 0
        ks_seg = abs(cum_b - cum_g)
        print(f"  {i * 10:>3}-{(i + 1) * 10}% {prob_sorted[e - 1]:>10.4f} {prob_sorted[s]:>10.4f}"
              f" {int(seg_bad):>8} {int(seg_good):>8}"
              f" {cum_b * 100:>9.2f}% {cum_g * 100:>11.2f}% {ks_seg:>8.4f}")
    print()
