"""
模型定义与训练模块
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, f1_score, recall_score, precision_score,
    accuracy_score, classification_report, confusion_matrix,
)
import xgboost as xgb

from .config import RANDOM_STATE


def build_models(ratio: float) -> dict:
    """构建 4 个对比模型。

    Args:
        ratio: 负样本/正样本比例，用于 scale_pos_weight。

    Returns:
        {name: model} 字典（未训练）。
    """
    return {
        "XGBoost+SMOTE": xgb.XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, eval_metric="auc", n_jobs=-1,
        ),
        "XGBoost+weight": xgb.XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=ratio,
            random_state=RANDOM_STATE, eval_metric="auc", n_jobs=-1,
        ),
        "RF+balanced": RandomForestClassifier(
            n_estimators=300, max_depth=10,
            class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "GBDT+SMOTE": GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1,
            random_state=RANDOM_STATE,
        ),
    }


def get_model_train_data(name: str, X_smote, y_smote, X_orig, y_orig):
    """根据模型名选择训练数据（SMOTE 模型用过采样数据，其他用原始数据）。

    Returns:
        (X_train, y_train)
    """
    if "SMOTE" in name:
        return X_smote, y_smote
    return X_orig, y_orig


def train_and_evaluate(
    X_smote, y_smote, X_orig, y_orig, X_test, y_test
) -> tuple[dict, str]:
    """训练 4 个模型并对比。

    Returns:
        (results, best_name) — results[name] = {model, y_prob, y_pred, auc, f1, ...}
    """
    print("\n" + "=" * 70)
    print("模型训练与对比")
    print("=" * 70)

    ratio = (y_orig == 0).sum() / (y_orig == 1).sum()
    models = build_models(ratio)
    results = {}

    print(f"\n{'Model':<20} {'AUC':>8} {'F1':>8} {'Recall':>8} {'Precision':>10} {'Accuracy':>10}")
    print("-" * 70)

    for name, model in models.items():
        print(f"\n--- 训练 {name} ---")
        X_train, y_train = get_model_train_data(name, X_smote, y_smote, X_orig, y_orig)
        model.fit(X_train, y_train)

        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        auc_val = roc_auc_score(y_test, y_prob)
        results[name] = {
            "model": model,
            "y_prob": y_prob,
            "y_pred": y_pred,
            "auc": auc_val,
            "f1": f1_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "acc": accuracy_score(y_test, y_pred),
        }
        r = results[name]
        print(f"{name:<20} {r['auc']:>8.4f} {r['f1']:>8.4f} {r['recall']:>8.4f} {r['precision']:>10.4f} {r['acc']:>10.4f}")

    best_name = max(results, key=lambda k: results[k]["auc"])
    print(f"\n最佳模型 (按AUC): {best_name} (AUC={results[best_name]['auc']:.4f})")

    # 详细报告
    print(f"\n--- {best_name} 详细分类报告 ---")
    print(classification_report(y_test, results[best_name]["y_pred"], target_names=["不违约", "违约"]))
    cm = confusion_matrix(y_test, results[best_name]["y_pred"])
    print(f"混淆矩阵:")
    print(f"  TN={cm[0, 0]:>5}  FP={cm[0, 1]:>5}")
    print(f"  FN={cm[1, 0]:>5}  TP={cm[1, 1]:>5}")

    return results, best_name
