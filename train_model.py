"""
模型训练 + Joblib 持久化

从 credit_card_default 包导入特征工程和特征选择逻辑（唯一来源），
训练 RandomForest 模型并保存为 joblib 文件。

运行:
  python train_model.py

输出:
  models/model.joblib         — 训练好的模型
  models/feature_list.json    — 选中特征列表
  models/metadata.json        — 模型元信息
"""

import json
import joblib
import warnings

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, classification_report

from credit_card_default.config import RANDOM_STATE, TEST_SIZE, MODEL_DIR
from credit_card_default.data_loader import load_data
from credit_card_default.preprocessing import feature_engineering, prepare_features
from credit_card_default.features import select_features

warnings.filterwarnings("ignore")


def main():
    print("=" * 60)
    print("模型训练 + Joblib 持久化")
    print("=" * 60)

    # 1. 加载数据
    df = load_data()
    print(f"数据集: {df.shape}")

    # 2. 特征工程（从包导入，不再重复）
    df = feature_engineering(df)
    X, y = prepare_features(df)
    print(f"特征工程后: {X.shape}")

    # 3. 划分数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # 4. 特征选择（从包导入，不再重复）
    selected_features = select_features(X_train, y_train)
    X_train_sel = X_train[selected_features].copy()
    X_test_sel = X_test[selected_features].copy()
    print(f"选中特征: {len(selected_features)} 个")
    print(f"  {selected_features}")

    # 5. 训练最佳模型
    print("\n训练 RandomForest + class_weight='balanced' ...")
    model = RandomForestClassifier(
        n_estimators=300, max_depth=10,
        class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    model.fit(X_train_sel, y_train)

    # 6. 评估
    y_prob = model.predict_proba(X_test_sel)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)
    print(f"\nAUC: {auc:.4f}")
    print(f"F1:  {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=["不违约", "违约"]))

    # 7. 保存模型
    joblib.dump(model, MODEL_DIR / "model.joblib", compress=3)
    print(f"\n模型已保存: {MODEL_DIR / 'model.joblib'}")

    # 8. 保存特征列表
    with open(MODEL_DIR / "feature_list.json", "w", encoding="utf-8") as f:
        json.dump({
            "selected_features": selected_features,
            "raw_columns": list(X.columns),
            "n_features": len(selected_features),
        }, f, ensure_ascii=False, indent=2)
    print(f"特征列表已保存: {MODEL_DIR / 'feature_list.json'}")

    # 9. 保存元信息
    import sklearn
    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "model_type": "RandomForestClassifier",
            "params": {
                "n_estimators": 300,
                "max_depth": 10,
                "class_weight": "balanced",
                "random_state": RANDOM_STATE,
            },
            "metrics": {"auc": round(auc, 4), "f1": round(f1, 4)},
            "feature_engineering": [
                "EDUCATION: 0/4/5/6 -> 4",
                "MARRIAGE: 0 -> 3",
                "PAY_1~6: negative -> 0",
                "11 derived features",
            ],
            "train_samples": len(X_train_sel),
            "test_samples": len(X_test_sel),
            "sklearn_version": sklearn.__version__,
        }, f, ensure_ascii=False, indent=2)
    print(f"元信息已保存: {MODEL_DIR / 'metadata.json'}")

    print("\n" + "=" * 60)
    print("完成！模型文件在 models/ 目录下")
    print("=" * 60)


if __name__ == "__main__":
    main()
