"""
配置模块 — 路径、常量、全局设置
"""

from pathlib import Path

# ============================================================
# 路径
# ============================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "default_credit.xls"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models"

# 确保输出目录存在
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# ============================================================
# 常量
# ============================================================
RANDOM_STATE = 42
TEST_SIZE = 0.2

# 原始列名映射（UCI 数据集 header=1 后的列名修正）
COLUMN_RENAME = {
    "default payment next month": "DEFAULT",
    "PAY_0": "PAY_1",
}

# 训练时丢弃的列
DROP_COLUMNS = ["DEFAULT", "ID"]

# matplotlib 中文支持
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
