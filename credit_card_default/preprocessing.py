"""
预处理模块 — 特征工程（唯一真实来源）

本模块是特征工程的唯一实现，train_model.py、app.py、run_analysis.py 都从这里导入，
杜绝重复代码。
"""

import pandas as pd

# 常量：账单列、还款列、PAY 状态列
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
PAY_STATUS_COLS = [f"PAY_{i}" for i in range(1, 7)]

# 衍生特征列表（供外部引用）
DERIVED_FEATURES = [
    "AVG_BILL_6M", "AVG_PAY_6M", "PAY_RATIO_1", "MAX_DELAY",
    "NUM_DELAY_MONTHS", "UTILIZATION_1", "TOTAL_BILL_6M",
    "TOTAL_PAY_6M", "AVG_UTILIZATION", "PAY_STD_6M", "BILL_TREND",
]


def _clean_education(df: pd.DataFrame) -> pd.DataFrame:
    """EDUCATION: 0/4/5/6 → 4(other)"""
    df["EDUCATION"] = df["EDUCATION"].apply(lambda x: 4 if x in [0, 4, 5, 6] else x)
    return df


def _clean_marriage(df: pd.DataFrame) -> pd.DataFrame:
    """MARRIAGE: 0 → 3(other)"""
    df["MARRIAGE"] = df["MARRIAGE"].apply(lambda x: 3 if x == 0 else x)
    return df


def _clean_pay_status(df: pd.DataFrame) -> pd.DataFrame:
    """PAY_1~6: 负值 → 0（按时还款）"""
    for col in PAY_STATUS_COLS:
        df[col] = df[col].apply(lambda x: 0 if x < 0 else x)
    return df


def _add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """构造 11 个衍生特征"""
    df["AVG_BILL_6M"] = df[BILL_COLS].mean(axis=1)
    df["AVG_PAY_6M"] = df[PAY_AMT_COLS].mean(axis=1)
    df["PAY_RATIO_1"] = df["PAY_AMT1"] / (df["BILL_AMT1"].abs() + 1)
    df["MAX_DELAY"] = df[PAY_STATUS_COLS].max(axis=1)
    df["NUM_DELAY_MONTHS"] = (df[PAY_STATUS_COLS] > 0).sum(axis=1)
    df["UTILIZATION_1"] = df["BILL_AMT1"] / (df["LIMIT_BAL"] + 1)
    df["TOTAL_BILL_6M"] = df[BILL_COLS].sum(axis=1)
    df["TOTAL_PAY_6M"] = df[PAY_AMT_COLS].sum(axis=1)
    df["AVG_UTILIZATION"] = df[BILL_COLS].sum(axis=1) / (df["LIMIT_BAL"] * 6 + 1)
    df["PAY_STD_6M"] = df[PAY_AMT_COLS].std(axis=1).fillna(0)
    df["BILL_TREND"] = df["BILL_AMT1"] - df["BILL_AMT6"]
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """完整特征工程：数据清洗 + 衍生特征构造。

    这是全项目唯一的特征工程实现，训练和服务都调用此函数，
    保证训练特征和推理特征完全一致。

    Args:
        df: 原始 DataFrame（已重命名列）。

    Returns:
        处理后的 DataFrame（不修改原对象）。
    """
    df = df.copy()
    df = _clean_education(df)
    df = _clean_marriage(df)
    df = _clean_pay_status(df)
    df = _add_derived_features(df)
    return df


def prepare_features(df: pd.DataFrame, selected_features: list[str] | None = None):
    """从特征工程后的 DataFrame 中提取 X, y。

    Args:
        df: feature_engineering() 的返回值。
        selected_features: 若提供，只保留这些特征。

    Returns:
        (X, y) — 特征矩阵和目标向量。
    """
    from .config import DROP_COLUMNS

    y = df["DEFAULT"]
    X = df.drop(columns=DROP_COLUMNS, errors="ignore")
    if selected_features is not None:
        X = X[selected_features].copy()
    return X, y
