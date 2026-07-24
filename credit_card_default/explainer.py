"""
SHAP 模型解释模块
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from .config import OUTPUT_DIR


def _extract_shap_values(shap_values) -> np.ndarray:
    """处理不同模型返回的 SHAP 值格式。

    - XGBoost: (n_samples, n_features)
    - RandomForest: list [class0, class1] 或 3D (n, feat, 2)
    """
    if isinstance(shap_values, list):
        return np.array(shap_values[1])
    shap_values = np.array(shap_values)
    if shap_values.ndim == 3:
        return shap_values[:, :, 1]
    return shap_values


def _extract_base_value(expected_value) -> float:
    """提取正类的 base value"""
    if isinstance(expected_value, (list, np.ndarray)):
        return float(expected_value[1])
    return float(expected_value)


def model_interpretation(model, X_test, y_test, y_prob, feature_names):
    """SHAP 全局解释 + 单客户解释 + 风险因素分析。

    Returns:
        (selected_idx, customer) — 被选中的客户索引和特征。
    """
    print("\n" + "=" * 70)
    print("模型解释 — SHAP 分析 + 为什么该客户被判违约？")
    print("=" * 70)

    y_pred = (y_prob >= 0.5).astype(int)
    y_true = np.array(y_test)

    # 选一个高概率真阳性客户
    tp_mask = (y_pred == 1) & (y_true == 1)
    tp_indices = np.where(tp_mask)[0]
    selected_idx = tp_indices[np.argmax(y_prob[tp_indices])]

    print(f"\n--- 选中的客户 ---")
    print(f"  测试集索引: {selected_idx}")
    print(f"  预测违约概率: {y_prob[selected_idx]:.4f}")
    print(f"  实际标签: 违约")

    customer = X_test.iloc[selected_idx]
    explainer = shap.TreeExplainer(model)
    base_value = _extract_base_value(explainer.expected_value)

    # --- 全局解释 ---
    _global_shap(explainer, X_test, feature_names)

    # --- 单客户解释 ---
    _individual_shap(explainer, customer, selected_idx, y_prob, feature_names, base_value)

    # --- 客户画像 vs 群体统计 ---
    _customer_vs_group(customer, X_test, y_true, feature_names)

    # --- 违约 vs 不违约对比 ---
    _default_vs_nondefault(X_test, y_true, feature_names)

    return selected_idx, customer


def _global_shap(explainer, X_test, feature_names):
    """SHAP 全局特征重要性"""
    print(f"\n--- SHAP 全局特征重要性 ---")

    n_explain = min(1000, len(X_test))
    X_explain = X_test.iloc[:n_explain]
    shap_values = _extract_shap_values(explainer.shap_values(X_explain))

    global_imp = np.abs(shap_values).mean(axis=0).ravel()
    shap_imp_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP_Importance": global_imp,
    }).sort_values("SHAP_Importance", ascending=False)
    print(shap_imp_df.head(15).to_string(index=False))

    # summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_explain, feature_names=feature_names, show=False, max_display=15)
    plt.title("SHAP Summary Plot — 全局特征重要性", fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "06_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[图表已保存] output/06_shap_summary.png")

    # bar plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_explain, feature_names=feature_names, plot_type="bar", show=False, max_display=15)
    plt.title("SHAP Feature Importance (|SHAP|)", fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "07_shap_importance_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[图表已保存] output/07_shap_importance_bar.png")

    return shap_imp_df


def _individual_shap(explainer, customer, selected_idx, y_prob, feature_names, base_value):
    """SHAP 单客户解释"""
    print(f"\n--- SHAP 单客户解释 — 为什么该客户被判违约？ ---")

    customer_shap = _extract_shap_values(explainer.shap_values(customer.values.reshape(1, -1)))
    if customer_shap.ndim > 1:
        customer_shap = customer_shap[0]

    print(f"\n  SHAP 基准值 (base value): {base_value:.4f}")
    print(f"  模型预测值: {y_prob[selected_idx]:.4f}")
    print(f"  SHAP 贡献总和: {customer_shap.sum():.4f}")
    print(f"  验证: base + sum(shap) = {base_value + customer_shap.sum():.4f}")

    # 贡献分解表
    shap_detail = pd.DataFrame({
        "Feature": feature_names,
        "Value": customer.values,
        "SHAP_Value": customer_shap,
        "SHAP_Abs": np.abs(customer_shap),
    }).sort_values("SHAP_Abs", ascending=False)

    print(f"\n  --- 该客户 SHAP 贡献分解 (按|SHAP|降序) ---")
    print(f"  {'特征':<20} {'客户值':>12} {'SHAP值':>10} {'方向':>8}")
    print("  " + "-" * 55)
    for _, row in shap_detail.head(15).iterrows():
        direction = "↑ 推高违约" if row["SHAP_Value"] > 0 else "↓ 降低违约"
        print(f"  {row['Feature']:<20} {row['Value']:>12.2f} {row['SHAP_Value']:>+10.4f} {direction:>8}")

    # waterfall
    plt.figure(figsize=(10, 8))
    shap.waterfall_plot(
        shap.Explanation(
            values=customer_shap, base_values=base_value,
            data=customer.values, feature_names=feature_names,
        ),
        max_display=15, show=False,
    )
    plt.title(f"SHAP Waterfall — 客户 #{selected_idx} 违约概率分解", fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "08_shap_waterfall.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[图表已保存] output/08_shap_waterfall.png")

    # force plot
    plt.figure(figsize=(14, 4))
    shap.force_plot(
        base_value, customer_shap, customer.values,
        feature_names=feature_names, matplotlib=True, show=False,
    )
    plt.title(f"SHAP Force Plot — 客户 #{selected_idx}", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "09_shap_force_plot.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[图表已保存] output/09_shap_force_plot.png")

    # 决策路径总结
    print(f"\n--- SHAP 决策路径总结 ---")
    print(f"  基准违约概率: {base_value:.4f}")
    print(f"  最终预测概率: {y_prob[selected_idx]:.4f}")
    print(f"  概率提升: {y_prob[selected_idx] - base_value:+.4f}")

    print(f"\n  → 正向贡献最大（推高违约）:")
    for _, row in shap_detail[shap_detail["SHAP_Value"] > 0].head(5).iterrows():
        print(f"    {row['Feature']:<20} SHAP={row['SHAP_Value']:+.4f} (值={row['Value']:.2f})")

    print(f"  → 负向贡献最大（降低违约）:")
    for _, row in shap_detail[shap_detail["SHAP_Value"] < 0].head(5).iterrows():
        print(f"    {row['Feature']:<20} SHAP={row['SHAP_Value']:+.4f} (值={row['Value']:.2f})")

    pos_sum = customer_shap[customer_shap > 0].sum()
    neg_sum = customer_shap[customer_shap < 0].sum()
    print(f"\n  正向总和: {pos_sum:+.4f}  负向总和: {neg_sum:+.4f}  净贡献: {customer_shap.sum():+.4f}")
    print(f"  最终概率 = base + 净贡献 = {base_value + customer_shap.sum():.4f}")


def _customer_vs_group(customer, X_test, y_true, feature_names):
    """客户画像 vs 群体统计"""
    print(f"\n--- 客户画像 vs 群体统计 ---")
    print(f"{'特征':<20} {'客户值':>12} {'群体均值':>12} {'群体中位':>12} {'偏离方向':>10}")
    print("-" * 70)

    # 取前 15 个重要特征
    for feat in feature_names[:15]:
        if feat not in X_test.columns:
            continue
        val = customer[feat]
        mean = X_test[feat].mean()
        median = X_test[feat].median()
        if val > mean * 1.2:
            direction = "↑ 偏高"
        elif val < mean * 0.8:
            direction = "↓ 偏低"
        else:
            direction = "  正常"
        print(f"{feat:<20} {val:>12.2f} {mean:>12.2f} {median:>12.2f} {direction:>10}")

    # 关键风险因素
    print(f"\n--- 关键风险因素分析 ---")
    risk_factors = _identify_risk_factors(customer)
    if risk_factors:
        for rf in risk_factors:
            print(rf)
    else:
        print("  未检测到明显风险因素（可能是模型综合判断）")


def _identify_risk_factors(customer) -> list[str]:
    """识别客户的关键风险因素"""
    factors = []
    pay_cols = [f"PAY_{i}" for i in range(1, 7)]

    for col in pay_cols:
        if col in customer.index:
            val = customer[col]
            if val >= 1:
                factors.append(f"  ⚠ {col} = {int(val)}: 已逾期 {int(val)} 个月 → 强违约信号")

    if "UTILIZATION_1" in customer.index and customer["UTILIZATION_1"] > 0.8:
        factors.append(f"  ⚠ UTILIZATION_1 = {customer['UTILIZATION_1']:.2f}: 额度利用率 >80% → 资金紧张")

    if "MAX_DELAY" in customer.index and customer["MAX_DELAY"] >= 2:
        factors.append(f"  ⚠ MAX_DELAY = {int(customer['MAX_DELAY'])}: 6个月内最长逾期 {int(customer['MAX_DELAY'])} 个月")

    if "NUM_DELAY_MONTHS" in customer.index and customer["NUM_DELAY_MONTHS"] >= 2:
        factors.append(f"  ⚠ NUM_DELAY_MONTHS = {int(customer['NUM_DELAY_MONTHS'])}: 6个月中 {int(customer['NUM_DELAY_MONTHS'])} 个月有逾期")

    if "PAY_RATIO_1" in customer.index and customer["PAY_RATIO_1"] < 0.1:
        factors.append(f"  ⚠ PAY_RATIO_1 = {customer['PAY_RATIO_1']:.4f}: 近期还款比例极低")

    if "LIMIT_BAL" in customer.index and customer["LIMIT_BAL"] < 50000:
        factors.append(f"  ⚠ LIMIT_BAL = {customer['LIMIT_BAL']:.0f}: 信用额度较低")

    if "BILL_TREND" in customer.index and customer["BILL_TREND"] > 0:
        factors.append(f"  ⚠ BILL_TREND = {customer['BILL_TREND']:.2f}: 账单金额上升 → 负债在增加")

    return factors


def _default_vs_nondefault(X_test, y_true, feature_names):
    """违约客户 vs 不违约客户特征对比"""
    print(f"\n--- 违约客户 vs 不违约客户特征均值对比 ---")
    default_mask = y_true == 1
    nondefault_mask = y_true == 0

    print(f"{'特征':<20} {'违约客户均值':>14} {'不违约客户均值':>16} {'差异':>10}")
    print("-" * 65)
    for feat in feature_names[:10]:
        if feat not in X_test.columns:
            continue
        d_mean = X_test.loc[default_mask, feat].mean()
        nd_mean = X_test.loc[nondefault_mask, feat].mean()
        print(f"{feat:<20} {d_mean:>14.2f} {nd_mean:>16.2f} {d_mean - nd_mean:>+10.2f}")

    # 对比图
    fig, ax = plt.subplots(figsize=(12, 6))
    compare_feats = [f for f in feature_names[:10] if f in X_test.columns]
    x_pos = np.arange(len(compare_feats))
    d_vals = [X_test.loc[default_mask, f].mean() for f in compare_feats]
    nd_vals = [X_test.loc[nondefault_mask, f].mean() for f in compare_feats]

    max_vals = [max(abs(d), abs(nd), 1e-8) for d, nd in zip(d_vals, nd_vals)]
    d_norm = [d / m for d, m in zip(d_vals, max_vals)]
    nd_norm = [nd / m for nd, m in zip(nd_vals, max_vals)]

    ax.barh(x_pos - 0.2, d_norm, 0.4, color="coral", label="违约客户")
    ax.barh(x_pos + 0.2, nd_norm, 0.4, color="steelblue", label="不违约客户")
    ax.set_yticks(x_pos)
    ax.set_yticklabels(compare_feats)
    ax.set_xlabel("标准化均值")
    ax.set_title("违约 vs 不违约客户特征对比 (标准化)")
    ax.legend()
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "10_default_vs_nondefault.png", dpi=150)
    plt.close()
    print(f"\n[图表已保存] output/10_default_vs_nondefault.png")
