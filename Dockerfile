# ============================================================
# 信用卡违约预测 API — Dockerfile
# ============================================================
# 构建: docker build -t credit-default-api .
# 运行: docker run -p 8000:8000 credit-default-api
# 测试: curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @sample_request.json
# ============================================================

FROM python:3.11-slim

LABEL maintainer="陆师傅"
LABEL description="信用卡违约预测 API — RandomForest + SHAP"

WORKDIR /app

# 安装系统依赖（编译 shap/numpy C 扩展需要）
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# 先复制 requirements.txt，利用 Docker 缓存层加速构建
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制 Python 包
COPY credit_card_default/ ./credit_card_default/

# 复制入口脚本
COPY app.py train_model.py run_analysis.py ./

# 复制示例请求
COPY sample_request.json sample_request_safe.json ./

# 复制模型文件（训练好的 joblib 模型）
COPY models/ ./models/

# 复制数据文件（用于完整复现训练流程）
COPY default_credit.xls ./

# 暴露端口
EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# 启动命令
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
