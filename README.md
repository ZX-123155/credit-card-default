# 信用卡违约预测 — 机器学习全流程项目

> UCI Default of Credit Card Clients 数据集 | 类别不平衡 → 特征选择 → 模型训练 → SHAP 解释 → FastAPI 服务化 → Docker 容器化

## 项目概述

本项目完整覆盖了机器学习模型从数据分析到生产部署的全生命周期：

| 阶段 | 内容 | 产出 |
|------|------|------|
| **数据分析** | EDA、目标分布、特征分布 | 10 张可视化图表 |
| **特征工程** | 数据清洗 + 11 个衍生特征 | 23 → 34 个特征 |
| **特征选择** | ANOVA F-test + Mutual Information + RandomForest 重要性 | 34 → 19 个特征 |
| **不平衡处理** | SMOTE + scale_pos_weight + class_weight 三策略对比 | SMOTE 合成 13382 个样本 |
| **模型训练** | XGBoost / RandomForest / GBDT 四模型对比 | RF+balanced 最佳 (AUC=0.7746) |
| **模型评估** | ROC 曲线 + KS 曲线 + 十等分 KS 表 | KS=0.4183 |
| **模型解释** | SHAP 全局 summary + 单客户 waterfall + force plot | 完整决策路径分解 |
| **模型持久化** | Joblib 保存模型 + 特征列表 + 元信息 | `models/` 目录 |
| **API 服务** | FastAPI /predict + /predict/explain 接口 | 5 个 REST 端点 |
| **容器化** | Dockerfile + docker-compose | 一键构建部署 |

## 项目结构

```
credit/
├── credit_card_default/          # Python 包（核心逻辑）
│   ├── __init__.py
│   ├── config.py                 # 配置（路径、常量、matplotlib）
│   ├── data_loader.py            # 数据加载
│   ├── preprocessing.py          # 特征工程（唯一真实来源）
│   ├── features.py               # 特征选择（F-test / MI / RF）
│   ├── imbalance.py              # 类别不平衡处理（SMOTE）
│   ├── models.py                 # 模型定义与训练
│   ├── evaluation.py             # ROC / KS 曲线
│   ├── explainer.py              # SHAP 模型解释
│   ├── eda.py                    # EDA 与可视化
│   └── schemas.py                # Pydantic 请求模型
├── app.py                        # FastAPI 服务入口
├── train_model.py                # 模型训练 + Joblib 持久化
├── run_analysis.py               # 完整分析入口（EDA + 训练 + SHAP + 图表）
├── default_credit.xls            # UCI 数据集（30000 × 25）
├── models/                       # 训练好的模型文件
│   ├── model.joblib              # RandomForest 模型
│   ├── feature_list.json         # 选中特征列表
│   └── metadata.json             # 模型元信息
├── output/                       # 可视化图表（10 张 PNG，运行后生成）
├── sample_request.json           # 高风险客户示例请求
├── sample_request_safe.json      # 低风险客户示例请求
├── requirements.txt              # Python 依赖
├── Dockerfile                    # Docker 镜像构建文件
├── docker-compose.yml            # Docker Compose 一键启动
├── .dockerignore                 # Docker 构建忽略文件
├── .gitignore                    # Git 忽略文件
├── test_api.sh                   # API 测试脚本
└── README.md                     # 本文件
```

### 模块化设计说明

特征工程（`preprocessing.py`）是全项目**唯一实现**，`train_model.py`、`app.py`、`run_analysis.py` 全部从这里导入，保证训练特征和推理特征完全一致，杜绝重复代码。

## 快速开始

### 方式一：Docker 直接运行（推荐，无需配置环境）

#### 1. 克隆项目

```bash
git clone https://github.com/<your-username>/credit-card-default.git
cd credit-card-default
```

#### 2. 构建镜像

```bash
docker build -t credit-default-api .
```

#### 3. 运行容器

```bash
docker run -d --name credit-api -p 8000:8000 credit-default-api
```

#### 4. 测试 API

```bash
# 健康检查
curl http://localhost:8000/health

# 预测
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @sample_request.json

# SHAP 解释
curl -X POST http://localhost:8000/predict/explain \
  -H "Content-Type: application/json" \
  -d @sample_request.json
```

#### 5. 访问 Swagger UI

浏览器打开 `http://localhost:8000/docs`

#### 6. 停止/删除容器

```bash
docker stop credit-api
docker rm credit-api
```

### 方式二：Docker Compose 一键启动

```bash
# 构建并启动（前台运行）
docker-compose up --build

# 或后台运行
docker-compose up -d --build

# 停止
docker-compose down
```

### 方式三：从 Docker Hub 拉取（如有发布）

```bash
docker pull <your-registry>/credit-default-api:latest
docker run -p 8000:8000 <your-registry>/credit-default-api:latest
```

### 方式四：本地运行

```bash
# 1. 创建 conda 环境
conda create -n credit python=3.11 -y
conda activate credit

# 2. 安装依赖
pip install -r requirements.txt

# 3. 训练模型（生成 models/ 目录）
python train_model.py

# 4. 启动 API 服务
uvicorn app:app --host 0.0.0.0 --port 8000

# 5. 测试
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @sample_request.json
```

### 方式五：运行完整分析

```bash
# 运行完整的数据分析 + 训练 + SHAP 解释（生成 10 张图表）
python run_analysis.py
# 查看图表: output/ 目录
```

## API 文档

启动服务后访问 `http://localhost:8000/docs` 查看交互式 API 文档（Swagger UI）。

### 端点一览

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | API 信息 |
| GET | `/health` | 健康检查 |
| GET | `/model/info` | 模型信息（类型、参数、指标、特征列表） |
| POST | `/predict` | 违约预测（返回概率 + 判定 + 风险等级） |
| POST | `/predict/explain` | 违约预测 + SHAP 贡献分解 |

### POST /predict

**请求体**（23 个原始特征）：

```json
{
  "LIMIT_BAL": 50000,
  "SEX": 1,
  "EDUCATION": 2,
  "MARRIAGE": 1,
  "AGE": 35,
  "PAY_1": 3, "PAY_2": 2, "PAY_3": 2, "PAY_4": 2, "PAY_5": 2, "PAY_6": 2,
  "BILL_AMT1": 10000, "BILL_AMT2": 8000, "BILL_AMT3": 8000,
  "BILL_AMT4": 6000, "BILL_AMT5": 5000, "BILL_AMT6": 4000,
  "PAY_AMT1": 0, "PAY_AMT2": 0, "PAY_AMT3": 0,
  "PAY_AMT4": 0, "PAY_AMT5": 0, "PAY_AMT6": 0
}
```

**响应**：

```json
{
  "prediction": 1,
  "prediction_label": "违约",
  "probability": 0.9081,
  "risk_level": "极高风险",
  "threshold": 0.5
}
```

### POST /predict/explain

**响应**（额外包含 SHAP 分解）：

```json
{
  "prediction": 1,
  "prediction_label": "违约",
  "probability": 0.9081,
  "base_value": 0.5002,
  "shap_sum": 0.4079,
  "verification": 0.9081,
  "top_risk_factors": [
    {"feature": "PAY_1", "value": 3.0, "shap_value": 0.101, "direction": "推高违约"},
    {"feature": "NUM_DELAY_MONTHS", "value": 6.0, "shap_value": 0.0849, "direction": "推高违约"},
    {"feature": "MAX_DELAY", "value": 3.0, "shap_value": 0.0734, "direction": "推高违约"}
  ],
  "top_protective_factors": [
    {"feature": "BILL_TREND", "value": 6000.0, "shap_value": -0.0171, "direction": "降低违约"}
  ]
}
```

### curl 测试

```bash
# 基本预测
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @sample_request.json

# SHAP 解释
curl -X POST http://localhost:8000/predict/explain \
  -H "Content-Type: application/json" \
  -d @sample_request.json

# 批量测试
bash test_api.sh
```

## 技术细节

### 数据集

- **来源**: UCI Machine Learning Repository (Default of Credit Card Clients)
- **样本量**: 30,000
- **特征数**: 23 个原始特征
- **目标**: `default payment next month` (0=不违约, 1=违约)
- **违约率**: 22.1%（类别不平衡）

### 特征工程

| 操作 | 说明 |
|------|------|
| EDUCATION 清洗 | 0/4/5/6 → 4(other) |
| MARRIAGE 清洗 | 0 → 3(other) |
| PAY_1~6 清洗 | 负值 → 0(按时还款) |
| AVG_BILL_6M | 6 个月平均账单 |
| AVG_PAY_6M | 6 个月平均还款 |
| PAY_RATIO_1 | 近期还款比例 = PAY_AMT1 / (BILL_AMT1 + 1) |
| MAX_DELAY | 6 个月最大逾期月数 |
| NUM_DELAY_MONTHS | 6 个月中有逾期的月数 |
| UTILIZATION_1 | 额度利用率 = BILL_AMT1 / LIMIT_BAL |
| TOTAL_BILL_6M | 6 个月账单总额 |
| TOTAL_PAY_6M | 6 个月还款总额 |
| AVG_UTILIZATION | 平均额度利用率 |
| PAY_STD_6M | 还款金额标准差 |
| BILL_TREND | 账单趋势 = BILL_AMT1 - BILL_AMT6 |

### 模型对比

| 模型 | AUC | F1 | KS | 说明 |
|------|-----|-----|-----|------|
| **RF + balanced** | **0.7746** | **0.5299** | **0.4183** | 最佳，class_weight='balanced' |
| XGBoost + weight | 0.7717 | 0.5297 | 0.4219 | scale_pos_weight |
| GBDT + SMOTE | 0.7647 | 0.5112 | 0.4041 | SMOTE 过采样 |
| XGBoost + SMOTE | 0.7635 | 0.5111 | 0.4087 | SMOTE + XGBoost |

### SHAP 解释

SHAP (SHapley Additive exPlanations) 将模型预测分解为：

```
预测值 = 基准值 (全样本平均) + Σ(每个特征的 SHAP 贡献)
```

- **正值（红色）**: 推高违约概率
- **负值（绿色）**: 降低违约概率
- **TreeExplainer**: 对树模型精确且高效（非近似）

## 复现步骤

1. **克隆项目**
   ```bash
   git clone https://github.com/<your-username>/credit-card-default.git
   cd credit-card-default
   ```

2. **安装依赖**
   ```bash
   conda create -n credit python=3.11 -y
   conda activate credit
   pip install -r requirements.txt
   ```

3. **（可选）运行完整分析**
   ```bash
   python run_analysis.py
   # 查看输出/ 目录下的 10 张图表
   ```

4. **训练模型**（如需重新训练）
   ```bash
   python train_model.py
   # 生成 models/model.joblib, models/feature_list.json, models/metadata.json
   ```

5. **启动 API**
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```

6. **测试**
   ```bash
   curl http://localhost:8000/health
   curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d @sample_request.json
   ```

## 环境说明

- **Python**: 3.11+
- **核心依赖**: scikit-learn 1.7.2, xgboost 2.1.4, shap 0.49.1, FastAPI 0.139.2
- **OS**: Windows / Linux / macOS 均可
- **Docker**: Python 3.11-slim 基础镜像
