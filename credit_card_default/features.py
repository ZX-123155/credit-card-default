"""
特征选择模块 — ANOVA F-test / Mutual Information / RandomForest 重要性
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif

from .config import RANDOM_STATE

TOP_K = 15  # 每种方法取 top-15，取并集


def select_features(X_train: pd.DataFrame, y_train: pd.Series) -> list[str]:
    """三种方法选特征，取并集。

    Args:
        X_train: 训练集特征。
        y_train: 训练集标签。

    Returns:
        选中特征名列表（按字母排序）。
    """
    # ANOVA F-test
    selector_f = SelectKBest(f_classif, k="all")
    selector_f.fit(X_train, y_train)
    top_f = set(
        pd.DataFrame({
            "Feature": X_train.columns,
            "F_Score": selector_f.scores_,
        })
        .sort_values("F_Score", ascending=False)
        .head(TOP_K)["Feature"]
    )

    # Mutual Information
    mi_selector = SelectKBest(mutual_info_classif, k="all")
    mi_selector.fit(X_train, y_train)
    top_mi = set(
        pd.DataFrame({
            "Feature": X_train.columns,
            "MI_Score": mi_selector.scores_,
        })
        .sort_values("MI_Score", ascending=False)
        .head(TOP_K)["Feature"]
    )

    # RandomForest 重要性
    rf_temp = RandomForestClassifier(
        n_estimators=100, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf_temp.fit(X_train, y_train)
    top_rf = set(
        pd.DataFrame({
            "Feature": X_train.columns,
            "RF_Importance": rf_temp.feature_importances_,
        })
        .sort_values("RF_Importance", ascending=False)
        .head(TOP_K)["Feature"]
    )

    return sorted(top_f | top_mi | top_rf)


def get_feature_scores(X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, pd.DataFrame]:
    """返回三种方法的完整评分表（供可视化使用）。

    Returns:
        {"f_test": df, "mutual_info": df, "rf_importance": df}
    """
    selector_f = SelectKBest(f_classif, k="all")
    selector_f.fit(X_train, y_train)
    f_scores = pd.DataFrame({
        "Feature": X_train.columns,
        "F_Score": selector_f.scores_,
    }).sort_values("F_Score", ascending=False)

    mi_selector = SelectKBest(mutual_info_classif, k="all")
    mi_selector.fit(X_train, y_train)
    mi_scores = pd.DataFrame({
        "Feature": X_train.columns,
        "MI_Score": mi_selector.scores_,
    }).sort_values("MI_Score", ascending=False)

    rf_temp = RandomForestClassifier(
        n_estimators=100, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf_temp.fit(X_train, y_train)
    rf_imp = pd.DataFrame({
        "Feature": X_train.columns,
        "RF_Importance": rf_temp.feature_importances_,
    }).sort_values("RF_Importance", ascending=False)

    return {"f_test": f_scores, "mutual_info": mi_scores, "rf_importance": rf_imp}
