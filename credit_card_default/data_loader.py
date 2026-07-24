"""
数据加载模块 — 读取 UCI 信用卡违约数据集
"""

import pandas as pd

from .config import DATA_PATH, COLUMN_RENAME


def load_data() -> pd.DataFrame:
    """加载 UCI Default of Credit Card Clients 数据集。

    Returns:
        DataFrame，列名已修正（PAY_0 → PAY_1，default payment next month → DEFAULT）。
    """
    df = pd.read_excel(DATA_PATH, header=1)
    df.rename(columns=COLUMN_RENAME, inplace=True)
    return df
