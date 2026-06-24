"""事件级变料/质量特征。"""
from __future__ import annotations

import numpy as np
import pandas as pd

BURDEN_COLS = ["pig", "all_quality", "consumption", "fuel_rate", "coke_rate"]


def build_burden_features(row: pd.Series, burden: pd.DataFrame) -> dict[str, float]:
    ref_time = row["reference_time"]
    past = burden[burden["cal_time"] <= ref_time].sort_values("cal_time")
    feats: dict[str, float] = {}

    if past.empty:
        for col in BURDEN_COLS:
            feats[f"burden_{col}"] = np.nan
            feats[f"burden_{col}_delta"] = np.nan
        feats["hours_since_burden_change"] = np.nan
        return feats

    last = past.iloc[-1]
    for col in BURDEN_COLS:
        feats[f"burden_{col}"] = float(last[col])
        if len(past) >= 2:
            feats[f"burden_{col}_delta"] = float(last[col] - past.iloc[-2][col])
        else:
            feats[f"burden_{col}_delta"] = np.nan

    feats["hours_since_burden_change"] = (
        ref_time - last["cal_time"]
    ).total_seconds() / 3600.0

    # 料制产铁潜力 proxy
    pig = feats["burden_pig"]
    cons = feats["burden_consumption"]
    qual = feats["burden_all_quality"]
    if np.isfinite(pig) and np.isfinite(cons) and cons > 0:
        feats["burden_iron_potential"] = pig * qual / cons
    else:
        feats["burden_iron_potential"] = np.nan

    return feats
