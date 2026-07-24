#!/bin/bash
# test_api.sh — 测试信用卡违约预测 API
# 使用: ./test_api.sh  (需要先启动 docker run -p 8000:8000 credit-default-api)

set -e

BASE_URL="http://localhost:8000"

echo "=========================================="
echo "信用卡违约预测 API 测试"
echo "=========================================="

# 1. 健康检查
echo ""
echo "--- 1. 健康检查 ---"
curl -s ${BASE_URL}/health | python3 -m json.tool

# 2. 模型信息
echo ""
echo "--- 2. 模型信息 ---"
curl -s ${BASE_URL}/model/info | python3 -m json.tool

# 3. 高风险客户预测
echo ""
echo "--- 3. 高风险客户预测（逾期+零还款）---"
curl -s -X POST ${BASE_URL}/predict \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 50000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
    "PAY_1": 3, "PAY_2": 2, "PAY_3": 2, "PAY_4": 2, "PAY_5": 2, "PAY_6": 2,
    "BILL_AMT1": 10000, "BILL_AMT2": 8000, "BILL_AMT3": 8000,
    "BILL_AMT4": 6000, "BILL_AMT5": 5000, "BILL_AMT6": 4000,
    "PAY_AMT1": 0, "PAY_AMT2": 0, "PAY_AMT3": 0,
    "PAY_AMT4": 0, "PAY_AMT5": 0, "PAY_AMT6": 0
  }' | python3 -m json.tool

# 4. 低风险客户预测
echo ""
echo "--- 4. 低风险客户预测（按时还款）---"
curl -s -X POST ${BASE_URL}/predict \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 300000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 2, "AGE": 28,
    "PAY_1": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 5000, "BILL_AMT2": 4000, "BILL_AMT3": 3000,
    "BILL_AMT4": 3000, "BILL_AMT5": 2000, "BILL_AMT6": 2000,
    "PAY_AMT1": 5000, "PAY_AMT2": 4000, "PAY_AMT3": 3000,
    "PAY_AMT4": 3000, "PAY_AMT5": 2000, "PAY_AMT6": 2000
  }' | python3 -m json.tool

# 5. SHAP 解释
echo ""
echo "--- 5. SHAP 解释（高风险客户）---"
curl -s -X POST ${BASE_URL}/predict/explain \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 50000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
    "PAY_1": 3, "PAY_2": 2, "PAY_3": 2, "PAY_4": 2, "PAY_5": 2, "PAY_6": 2,
    "BILL_AMT1": 10000, "BILL_AMT2": 8000, "BILL_AMT3": 8000,
    "BILL_AMT4": 6000, "BILL_AMT5": 5000, "BILL_AMT6": 4000,
    "PAY_AMT1": 0, "PAY_AMT2": 0, "PAY_AMT3": 0,
    "PAY_AMT4": 0, "PAY_AMT5": 0, "PAY_AMT6": 0
  }' | python3 -c "
import sys, json
data = json.load(sys.stdin)
print(f'预测: {data[\"prediction_label\"]} (概率={data[\"probability\"]})')
print(f'基准值: {data[\"base_value\"]} + SHAP总和: {data[\"shap_sum\"]} = {data[\"verification\"]}')
print(f'\nTop-3 风险因素:')
for f in data['top_risk_factors'][:3]:
    print(f'  {f[\"feature\"]:20s} 值={f[\"value\"]:>10.2f}  SHAP={f[\"shap_value\"]:+.4f}  {f[\"direction\"]}')
print(f'\nTop-3 保护因素:')
for f in data['top_protective_factors'][:3]:
    print(f'  {f[\"feature\"]:20s} 值={f[\"value\"]:>10.2f}  SHAP={f[\"shap_value\"]:+.4f}  {f[\"direction\"]}')
"

echo ""
echo "=========================================="
echo "测试完成!"
echo "=========================================="
