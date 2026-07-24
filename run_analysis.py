"""
完整分析入口 — 替代原 credit_default.py

运行:
  python run_analysis.py

产出:
  - output/ 目录下 10 张可视化图表
  - 控制台输出完整分析报告
"""

import warnings

from sklearn.model_selection import train_test_split

from credit_card_default.config import RANDOM_STATE, TEST_SIZE
from credit_card_default.data_loader import load_data
from credit_card_default.preprocessing import feature_engineering, prepare_features
from credit_card_default.features import select_features, get_feature_scores
from credit_card_default.imbalance import apply_smote, apply_undersample
from credit_card_default.models import train_and_evaluate
from credit_card_default.evaluation import plot_roc_curve, plot_ks_curve
from credit_card_default.explainer import model_interpretation
from credit_card_default.eda import run_eda, plot_imbalance, plot_feature_selection

warnings.filterwarnings("ignore")


def main():
    print("=" * 70)
    print("Default of Credit Card Clients — 信用卡违约预测")
    print("任务: 类别不平衡 | 特征选择 | ROC/KS曲线 | SHAP模型解释")
    print("=" * 70)

    # 1. 加载数据 + EDA
    df = load_data()
    run_eda(df)

    # 2. 特征工程
    print("\n" + "=" * 70)
    print("2. 特征工程")
    print("=" * 70)
    df = feature_engineering(df)
    print("EDUCATION 清洗: 0/4/5/6 → 4(other)")
    print("MARRIAGE 清洗: 0 → 3(other)")
    print("PAY_1~6 清洗: 负值 → 0(按时还款)")
    print(f"衍生特征: 11 个 (AVG_BILL_6M, PAY_RATIO_1, MAX_DELAY, ...)")
    print(f"总特征数: {df.shape[1]} (含ID和DEFAULT)")

    # 3. 准备 X, y + 划分
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\n训练集: {X_train.shape}, 测试集: {X_test.shape}")
    print(f"训练违约率: {y_train.mean():.4f}, 测试违约率: {y_test.mean():.4f}")

    # 4. 特征选择
    scores = get_feature_scores(X_train, y_train)
    plot_feature_selection(scores)
    selected_features = select_features(X_train, y_train)
    X_train_sel = X_train[selected_features].copy()
    X_test_sel = X_test[selected_features].copy()
    print(f"\n综合选择: {len(selected_features)} 个特征")
    print(f"  {selected_features}")

    # 5. 类别不平衡处理
    X_smote, y_smote = apply_smote(X_train_sel, y_train)
    X_under, y_under = apply_undersample(X_train_sel, y_train)
    plot_imbalance(y_train, y_smote, y_under)

    # 6. 模型训练与评估
    results, best_name = train_and_evaluate(
        X_smote, y_smote, X_train_sel, y_train, X_test_sel, y_test
    )

    # 7. ROC + KS 曲线
    plot_roc_curve(y_test, results)
    plot_ks_curve(y_test, results)

    # 8. SHAP 模型解释
    best_model = results[best_name]["model"]
    best_prob = results[best_name]["y_prob"]
    model_interpretation(best_model, X_test_sel, y_test, best_prob, selected_features)

    # 总结
    print("\n" + "=" * 70)
    print("总结")
    print("=" * 70)
    print(f"  数据集: UCI Default of Credit Card Clients (30000 x 25)")
    print(f"  违约率: {df['DEFAULT'].mean() * 100:.1f}% (类别不平衡)")
    print(f"  特征工程: 清洗 + 11 个衍生特征")
    print(f"  特征选择: F-test + MI + RF → {len(selected_features)} 个特征")
    print(f"  最佳模型: {best_name}")
    print(f"  AUC: {results[best_name]['auc']:.4f}")
    print(f"  F1:  {results[best_name]['f1']:.4f}")
    print(f"  输出图表: output/ 目录下 10 张 PNG")
    print("=" * 70)


if __name__ == "__main__":
    main()
