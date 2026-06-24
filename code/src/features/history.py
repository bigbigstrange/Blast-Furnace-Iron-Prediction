"""历史铁次特征：基于 reference_time 之前已完成的出铁实绩。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import HISTORY_LAGS


def _safe_mean(arr: np.ndarray) -> float:
    return float(np.mean(arr)) if len(arr) else np.nan


def _safe_std(arr: np.ndarray) -> float:
    return float(np.std(arr)) if len(arr) > 1 else np.nan


def build_history_features(
    row: pd.Series,
    history: pd.DataFrame,
) -> dict[str, float]:
    """对单样本，基于严格早于 reference_time 的历史铁次构造特征。"""
    ref_time = row["reference_time"]
    spout = row["spout_no"]
    past = history[history["reference_time"] < ref_time].sort_values("reference_time")

    feats: dict[str, float] = {
        "spout_no": float(spout),
        "history_count": float(len(past)),
    }

    if past.empty:
        for lag in HISTORY_LAGS:
            feats[f"prev_iron_{lag}"] = np.nan
            feats[f"prev_time_{lag}"] = np.nan
        feats.update(
            {
                "hours_since_last_tap": np.nan,
                "mean_iron_5": np.nan,
                "std_iron_5": np.nan,
                "mean_time_5": np.nan,
                "std_time_5": np.nan,
                "mean_iron_10": np.nan,
                "mean_time_10": np.nan,
                "same_spout_prev_iron_1": np.nan,
                "same_spout_mean_iron_5": np.nan,
                "prev_ladle_1": np.nan,
                "mean_ladle_5": np.nan,
                "mean_tap_interval_5": np.nan,
                "iron_per_min_last": np.nan,
                "cum_iron_24h": np.nan,
                "cum_iron_48h": np.nan,
                "n_taps_24h": np.nan,
            }
        )
        return feats

    irons = past["tap_iron"].to_numpy(dtype=float)
    times = past["tap_time_len"].to_numpy(dtype=float)
    ladle = past["ladle_count"].to_numpy(dtype=float) if "ladle_count" in past.columns else None
    ref_times = past["reference_time"]

    for lag in HISTORY_LAGS:
        feats[f"prev_iron_{lag}"] = irons[-lag] if len(irons) >= lag else np.nan
        feats[f"prev_time_{lag}"] = times[-lag] if len(times) >= lag else np.nan

    last_ref = ref_times.iloc[-1]
    feats["hours_since_last_tap"] = (ref_time - last_ref).total_seconds() / 3600.0

    tail5_iron = irons[-5:]
    tail5_time = times[-5:]
    feats["mean_iron_5"] = _safe_mean(tail5_iron)
    feats["std_iron_5"] = _safe_std(tail5_iron)
    feats["mean_time_5"] = _safe_mean(tail5_time)
    feats["std_time_5"] = _safe_std(tail5_time)
    feats["mean_iron_10"] = _safe_mean(irons[-10:])
    feats["mean_time_10"] = _safe_mean(times[-10:])

    same_spout = past[past["spout_no"] == spout]
    if same_spout.empty:
        feats["same_spout_prev_iron_1"] = np.nan
        feats["same_spout_mean_iron_5"] = np.nan
    else:
        ss_iron = same_spout["tap_iron"].to_numpy(dtype=float)
        feats["same_spout_prev_iron_1"] = float(ss_iron[-1])
        feats["same_spout_mean_iron_5"] = _safe_mean(ss_iron[-5:])

    if ladle is not None and len(ladle):
        feats["prev_ladle_1"] = float(ladle[-1])
        feats["mean_ladle_5"] = _safe_mean(ladle[-5:])
    else:
        feats["prev_ladle_1"] = np.nan
        feats["mean_ladle_5"] = np.nan

    if len(ref_times) >= 2:
        intervals = ref_times.diff().dt.total_seconds().dropna() / 3600.0
        feats["mean_tap_interval_5"] = _safe_mean(intervals.tail(5).to_numpy(dtype=float))
    else:
        feats["mean_tap_interval_5"] = np.nan

    if times[-1] > 0:
        feats["iron_per_min_last"] = irons[-1] / times[-1]
    else:
        feats["iron_per_min_last"] = np.nan

    for hours, suffix in ((24, "24h"), (48, "48h")):
        win_start = ref_time - pd.Timedelta(hours=hours)
        mask = (ref_times >= win_start) & (ref_times < ref_time)
        win_iron = past.loc[mask, "tap_iron"].to_numpy(dtype=float)
        feats[f"cum_iron_{suffix}"] = float(np.sum(win_iron)) if len(win_iron) else 0.0
        if suffix == "24h":
            feats["n_taps_24h"] = float(len(win_iron))

    return feats
