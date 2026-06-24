"""数据读取与基础清洗。"""
from __future__ import annotations

import pandas as pd

from .config import (
    BURDEN_CHANGE,
    OPERATION_HOURLY,
    TAP_HISTORY,
    TRAIN_SAMPLES,
)


def _parse_times(df: pd.DataFrame, time_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in time_cols:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col])
    return out


def load_train_samples() -> pd.DataFrame:
    df = pd.read_csv(TRAIN_SAMPLES)
    return _parse_times(df, ["reference_time"])


def load_tap_history() -> pd.DataFrame:
    df = pd.read_csv(TAP_HISTORY)
    return _parse_times(df, ["reference_time", "tap_end_time"])


def load_operation_hourly() -> pd.DataFrame:
    df = pd.read_csv(OPERATION_HOURLY)
    return _parse_times(df, ["clock"])


def load_burden_change() -> pd.DataFrame:
    df = pd.read_csv(BURDEN_CHANGE)
    return _parse_times(df, ["cal_time"])


def load_test_samples(test_key: str = "test_a") -> pd.DataFrame:
    from .config import TEST_SAMPLES

    path = TEST_SAMPLES[test_key]
    df = pd.read_csv(path)
    return _parse_times(df, ["reference_time"])


def build_base_history() -> pd.DataFrame:
    """合并训练期历史铁次，作为推理时的初始历史库。"""
    hist = load_tap_history()
    cols = [
        "sample_id",
        "tap_no",
        "spout_no",
        "reference_time",
        "tap_iron",
        "tap_time_len",
        "ladle_count",
    ]
    return hist[cols].sort_values("reference_time").reset_index(drop=True)


def history_record_from_row(row: pd.Series, iron: float, time_len: float) -> dict:
    """构造可追加到历史库的一条铁次记录。"""
    return {
        "sample_id": row.get("sample_id"),
        "tap_no": row.get("tap_no"),
        "spout_no": row["spout_no"],
        "reference_time": row["reference_time"],
        "tap_iron": iron,
        "tap_time_len": time_len,
        "ladle_count": row.get("ladle_count"),
    }
