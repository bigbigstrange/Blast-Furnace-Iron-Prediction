"""小时级炉况过程特征。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PROCESS_WINDOWS

PROCESS_COLS = [
    "air_volume",
    "cold_air_press",
    "hot_air_press",
    "oxygen",
    "hot_air_temp",
    "coal_rate",
    "humidity",
    "gas_rate",
    "furnace_top_press",
    "total_press_diff",
    "air_press_ratio",
    "furnace_top_temp_avg",
    "air_speed",
    "furnace_throat_temp",
]


def _window_stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    if len(values) == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_last": np.nan,
        }
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)) if len(values) > 1 else 0.0,
        f"{prefix}_last": float(values[-1]),
    }


def build_process_features(row: pd.Series, operation: pd.DataFrame) -> dict[str, float]:
    ref_time = row["reference_time"]
    past = operation[operation["clock"] <= ref_time].sort_values("clock")
    feats: dict[str, float] = {}

    for col in PROCESS_COLS:
        for win in PROCESS_WINDOWS:
            win_start = ref_time - pd.Timedelta(hours=win)
            seg = past[past["clock"] >= win_start][col].to_numpy(dtype=float)
            stats = _window_stats(seg, f"{col}_w{win}h")
            feats.update(stats)

        # 6h 斜率：末值 - 首值
        win_start = ref_time - pd.Timedelta(hours=6)
        seg = past[past["clock"] >= win_start][col].to_numpy(dtype=float)
        if len(seg) >= 2:
            feats[f"{col}_slope_6h"] = float(seg[-1] - seg[0])
        else:
            feats[f"{col}_slope_6h"] = np.nan

    # 机理组合特征（最近 6h 均值）
    def _mean_col(name: str) -> float:
        win_start = ref_time - pd.Timedelta(hours=6)
        seg = past[past["clock"] >= win_start][name].to_numpy(dtype=float)
        return float(np.mean(seg)) if len(seg) else np.nan

    air = _mean_col("air_volume")
    temp = _mean_col("hot_air_temp")
    oxy = _mean_col("oxygen")
    diff = _mean_col("total_press_diff")
    gas = _mean_col("gas_rate")

    feats["blast_energy_6h"] = air * temp * (1.0 + oxy / 10000.0) if np.isfinite(air) else np.nan
    feats["pressure_per_air_6h"] = diff / air if air and np.isfinite(air) and air > 0 else np.nan
    feats["gas_efficiency_x_air_6h"] = gas * air / 100.0 if np.isfinite(gas) and np.isfinite(air) else np.nan

    return feats
