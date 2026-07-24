"""
类别不平衡处理模块 — SMOTE / 欠采样 / class_weight
"""

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from .config import RANDOM_STATE


def apply_smote(X_train, y_train):
    """SMOTE 过采样。

    Returns:
        (X_smote, y_smote)
    """
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    return smote.fit_resample(X_train, y_train)


def apply_undersample(X_train, y_train):
    """随机欠采样（对比用）。

    Returns:
        (X_under, y_under)
    """
    under = RandomUnderSampler(random_state=RANDOM_STATE)
    return under.fit_resample(X_train, y_train)


def print_imbalance_stats(y_data, label: str):
    """打印类别分布统计"""
    counts = pd.Series(y_data).value_counts()
    print(f"  {label}:")
    print(f"    不违约 (0): {counts[0]} ({counts[0] / len(y_data) * 100:.1f}%)")
    print(f"    违约   (1): {counts[1]} ({counts[1] / len(y_data) * 100:.1f}%)")
    if len(counts) > 1 and counts[1] > 0:
        print(f"    不平衡比: {counts[0] / counts[1]:.2f} : 1")
