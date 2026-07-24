"""
信用卡违约预测 — FastAPI 服务

提供 /predict 和 /predict/explain 接口。
特征工程从 credit_card_default 包导入（与训练完全一致）。

启动:
  uvicorn app:app --host 0.0.0.0 --port 8000

测试:
  curl -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d @sample_request.json
"""

import json
import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

import shap

import warnings
warnings.filterwarnings("ignore")

from credit_card_default.config import MODEL_DIR
from credit_card_default.preprocessing import feature_engineering
from credit_card_default.schemas import CreditFeatures
from credit_card_default.explainer import _extract_shap_values, _extract_base_value


# ============================================================
# 加载模型（启动时一次性加载）
# ============================================================
print("正在加载模型...")
model = joblib.load(MODEL_DIR / "model.joblib")

with open(MODEL_DIR / "feature_list.json", "r", encoding="utf-8") as f:
    feature_info = json.load(f)
SELECTED_FEATURES = feature_info["selected_features"]

with open(MODEL_DIR / "metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

explainer = shap.TreeExplainer(model)
base_value = _extract_base_value(explainer.expected_value)

print(f"模型加载完成: {metadata['model_type']}")
print(f"AUC: {metadata['metrics']['auc']}, F1: {metadata['metrics']['f1']}")
print(f"特征数: {len(SELECTED_FEATURES)}")
print(f"SHAP 基准值: {base_value:.4f}")


# ============================================================
# 特征工程（调用包内统一实现）
# ============================================================
def apply_feature_engineering(data: dict) -> pd.DataFrame:
    """将原始特征字典转为特征工程后的 DataFrame，返回选中特征"""
    df = pd.DataFrame([data])
    df = feature_engineering(df)
    return df[SELECTED_FEATURES]


# ============================================================
# FastAPI 应用
# ============================================================
app = FastAPI(
    title="信用卡违约预测 API",
    description="基于 RandomForest + SHAP 的信用卡违约预测服务",
    version="1.0.0",
)


@app.get("/")
def root():
    """API 信息"""
    return {
        "service": "信用卡违约预测 API",
        "version": "1.0.0",
        "endpoints": {
            "GET /": "API 信息",
            "GET /health": "健康检查",
            "GET /model/info": "模型信息",
            "POST /predict": "违约预测（返回概率 + 判定）",
            "POST /predict/explain": "违约预测 + SHAP 解释",
        },
    }


@app.get("/health")
def health():
    """健康检查"""
    return {"status": "healthy", "model_loaded": model is not None}


@app.get("/model/info")
def model_info():
    """模型信息"""
    return {
        "model_type": metadata["model_type"],
        "params": metadata["params"],
        "metrics": metadata["metrics"],
        "n_features": metadata.get("n_features", len(SELECTED_FEATURES)),
        "selected_features": SELECTED_FEATURES,
        "feature_engineering": metadata["feature_engineering"],
        "sklearn_version": metadata["sklearn_version"],
    }


@app.post("/predict")
def predict(features: CreditFeatures):
    """违约预测：输入 23 个原始特征，返回违约概率 + 判定 + 风险等级"""
    data = features.model_dump()
    X = apply_feature_engineering(data)

    prob = float(model.predict_proba(X)[0, 1])
    prediction = int(prob >= 0.5)

    if prob < 0.2:
        risk_level = "低风险"
    elif prob < 0.5:
        risk_level = "中风险"
    elif prob < 0.8:
        risk_level = "高风险"
    else:
        risk_level = "极高风险"

    return {
        "prediction": prediction,
        "prediction_label": "违约" if prediction == 1 else "不违约",
        "probability": round(prob, 4),
        "risk_level": risk_level,
        "threshold": 0.5,
        "input_features": data,
    }


@app.post("/predict/explain")
def predict_with_explanation(features: CreditFeatures):
    """违约预测 + SHAP 贡献分解"""
    data = features.model_dump()
    X = apply_feature_engineering(data)

    prob = float(model.predict_proba(X)[0, 1])
    prediction = int(prob >= 0.5)

    shap_values = _extract_shap_values(explainer.shap_values(X))
    if shap_values.ndim > 1:
        shap_values = shap_values[0]

    # 构建贡献分解
    contributions = []
    for i, feat in enumerate(SELECTED_FEATURES):
        val = float(X.iloc[0, i])
        sv = float(shap_values[i])
        contributions.append({
            "feature": feat,
            "value": round(val, 2),
            "shap_value": round(sv, 4),
            "direction": "推高违约" if sv > 0 else "降低违约",
        })
    contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    top_positive = [c for c in contributions if c["shap_value"] > 0][:5]
    top_negative = [c for c in contributions if c["shap_value"] < 0][:5]

    return {
        "prediction": prediction,
        "prediction_label": "违约" if prediction == 1 else "不违约",
        "probability": round(prob, 4),
        "base_value": round(base_value, 4),
        "shap_sum": round(float(shap_values.sum()), 4),
        "verification": round(base_value + float(shap_values.sum()), 4),
        "top_risk_factors": top_positive,
        "top_protective_factors": top_negative,
        "all_contributions": contributions,
        "input_features": data,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
