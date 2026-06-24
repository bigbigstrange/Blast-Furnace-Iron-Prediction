"""项目路径与训练超参数配置。"""
from pathlib import Path

# 项目根目录: code/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "Datasets" / "初赛数据集"
TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR = DATA_ROOT / "test"

MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TRAIN_SAMPLES = TRAIN_DIR / "train_samples.csv"
TAP_HISTORY = TRAIN_DIR / "tap_history_train.csv"
OPERATION_HOURLY = TRAIN_DIR / "operation_hourly.csv"
BURDEN_CHANGE = TRAIN_DIR / "burden_change.csv"

TEST_SAMPLES = {
    "test_a": TEST_DIR / "test_a_samples.csv",
    "test_b": TEST_DIR / "test_b_samples.csv",
}

# 时间顺序验证：训练截止月（含）之前为 train，之后为 val
VAL_START = "2024-11-01"

# 炉况统计窗口（小时）
PROCESS_WINDOWS = (1, 6, 24, 72)

# 历史铁次回看条数
HISTORY_LAGS = (1, 2, 3, 5, 10)

LGB_IRON_PARAMS = {
    "objective": "regression",
    "metric": "mae",
    "boosting_type": "gbdt",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": 6,
    "min_child_samples": 30,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "verbose": -1,
    "n_jobs": -1,
    "seed": 42,
}

LGB_TIME_PARAMS = {
    **LGB_IRON_PARAMS,
    "num_leaves": 47,
}

NUM_BOOST_ROUND = 2000
EARLY_STOPPING_ROUNDS = 100
