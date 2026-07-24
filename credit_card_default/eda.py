"""
EDA 模块 — 探索性数据分析与可视化
"""

import pandas as pd
import matplotlib.pyplot as plt

from .config import OUTPUT_DIR
from .imbalance import print_imbalance_stats


def run_eda(df: pd.DataFrame):
    """执行 EDA 并保存图表"""
    print("=" * 70)
    print("1. 数据加载与 EDA")
    print("=" * 70)
    print(f"数据集形状: {df.shape}")
    print(f"\n列名: {list(df.columns)}")
    print(f"\n数据类型:\n{df.dtypes}")
    print(f"\n缺失值统计:\n{df.isnull().sum().to_string()}")
    print(f"\n基本统计:\n{df.describe().round(2).to_string()}")

    print(f"\n--- 目标变量分布 ---")
    print_imbalance_stats(df["DEFAULT"], "整体数据")
    print(f"  违约率: {df['DEFAULT'].mean():.4f}")

    print(f"\n--- EDUCATION 分布 ---")
    print(df["EDUCATION"].value_counts().sort_index().to_string())
    print(f"\n--- MARRIAGE 分布 ---")
    print(df["MARRIAGE"].value_counts().sort_index().to_string())
    print(f"\n--- PAY_1 (最近还款状态) 分布 ---")
    print(df["PAY_1"].value_counts().sort_index().to_string())

    # 目标分布图
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    counts = df["DEFAULT"].value_counts()
    counts.plot(kind="bar", ax=axes[0], color=["steelblue", "coral"])
    axes[0].set_title("目标变量分布 (DEFAULT)")
    axes[0].set_xticklabels(["不违约 (0)", "违约 (1)"], rotation=0)
    axes[0].set_ylabel("数量")
    for i, v in enumerate(counts):
        axes[0].text(i, v + 200, str(v), ha="center", fontweight="bold")

    df["LIMIT_BAL"].hist(bins=50, ax=axes[1], color="steelblue", edgecolor="white")
    axes[1].set_title("信用额度分布 (LIMIT_BAL)")
    axes[1].set_xlabel("额度 (NT$)")
    axes[1].set_ylabel("数量")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_eda_target_distribution.png", dpi=150)
    plt.close()
    print(f"\n[图表已保存] output/01_eda_target_distribution.png")


def plot_imbalance(y_train, y_smote, y_under):
    """不平衡处理对比图"""
    from .imbalance import print_imbalance_stats

    print("\n" + "=" * 70)
    print("3. 类别不平衡处理")
    print("=" * 70)

    print(f"\n--- 处理前 ---")
    print_imbalance_stats(y_train, "训练集")
    print(f"\n--- SMOTE 过采样后 ---")
    print_imbalance_stats(y_smote, "SMOTE 后")
    print(f"  新增合成样本: {len(y_smote) - len(y_train)}")
    print(f"\n--- 欠采样后（对比） ---")
    print_imbalance_stats(y_under, "欠采样后")
    print(f"  丢弃样本: {len(y_train) - len(y_under)}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (title, y_data) in zip(axes, [
        ("处理前", y_train), ("SMOTE后", y_smote), ("欠采样后", y_under),
    ]):
        counts = pd.Series(y_data).value_counts()
        counts.plot(kind="bar", ax=ax, color=["steelblue", "coral"])
        ax.set_title(title)
        ax.set_xticklabels(["不违约", "违约"], rotation=0)
        ax.set_ylabel("数量")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_imbalance_handling.png", dpi=150)
    plt.close()
    print(f"\n[图表已保存] output/02_imbalance_handling.png")


def plot_feature_selection(scores: dict):
    """特征选择对比图"""
    print("\n" + "=" * 70)
    print("4. 特征选择")
    print("=" * 70)

    print("\n--- ANOVA F-test ---")
    print(scores["f_test"].head(15).to_string(index=False))
    print("\n--- Mutual Information ---")
    print(scores["mutual_info"].head(15).to_string(index=False))
    print("\n--- RandomForest 重要性 ---")
    print(scores["rf_importance"].head(15).to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    scores["f_test"].head(15).plot.barh(x="Feature", y="F_Score", ax=axes[0], color="steelblue")
    axes[0].set_title("ANOVA F-test")
    axes[0].invert_yaxis()
    scores["mutual_info"].head(15).plot.barh(x="Feature", y="MI_Score", ax=axes[1], color="coral")
    axes[1].set_title("Mutual Information")
    axes[1].invert_yaxis()
    scores["rf_importance"].head(15).plot.barh(x="Feature", y="RF_Importance", ax=axes[2], color="seagreen")
    axes[2].set_title("RandomForest Importance")
    axes[2].invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_feature_selection.png", dpi=150)
    plt.close()
    print(f"\n[图表已保存] output/03_feature_selection.png")
