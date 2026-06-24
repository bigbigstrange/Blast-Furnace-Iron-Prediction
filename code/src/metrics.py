"""赛题评价指标。"""
from __future__ import annotations

import numpy as np


def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def score_main(y_iron_true, y_iron_pred, y_time_true, y_time_pred) -> dict[str, float]:
    w_iron = wmape(y_iron_true, y_iron_pred)
    w_time = wmape(y_time_true, y_time_pred)
    score = max(0.0, 100.0 * (1.0 - 0.5 * w_iron - 0.5 * w_time))
    return {
        "wmape_iron": w_iron,
        "wmape_time": w_time,
        "score_main": score,
        "mae_iron": mae(y_iron_true, y_iron_pred),
        "mae_time": mae(y_time_true, y_time_pred),
    }


def print_metrics(metrics: dict[str, float], title: str = "Validation") -> None:
    print(f"\n=== {title} ===")
    print(f"WMAPE_iron : {metrics['wmape_iron']:.4f} ({metrics['wmape_iron']*100:.2f}%)")
    print(f"WMAPE_time : {metrics['wmape_time']:.4f} ({metrics['wmape_time']*100:.2f}%)")
    print(f"Score_main : {metrics['score_main']:.2f}")
    print(f"MAE_iron   : {metrics['mae_iron']:.2f} t")
    print(f"MAE_time   : {metrics['mae_time']:.2f} min")
