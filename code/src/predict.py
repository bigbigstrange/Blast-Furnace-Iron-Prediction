"""测试集推理并生成 result.csv。"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import MODEL_DIR, OUTPUT_DIR
from .data_loader import (
    build_base_history,
    history_record_from_row,
    load_burden_change,
    load_operation_hourly,
    load_test_samples,
)
from .features import build_features_for_row


def _load_models() -> tuple[lgb.Booster, lgb.Booster, dict]:
    meta_path = MODEL_DIR / "model_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {meta_path}. Run training first: python run_train.py"
        )

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    iron_pkl = MODEL_DIR / "iron_model.pkl"
    time_pkl = MODEL_DIR / "time_model.pkl"
    if iron_pkl.exists() and time_pkl.exists():
        with open(iron_pkl, "rb") as f:
            iron_model = pickle.load(f)
        with open(time_pkl, "rb") as f:
            time_model = pickle.load(f)
    else:
        iron_model = lgb.Booster(model_file=str(MODEL_DIR / "lgb_iron.txt"))
        time_model = lgb.Booster(model_file=str(MODEL_DIR / "lgb_time.txt"))
    return iron_model, time_model, meta


def _postprocess(pred_iron: np.ndarray, pred_time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """物理合理性裁剪（基于训练集分布的经验范围）。"""
    pred_iron = np.clip(pred_iron, 100.0, 1400.0)
    pred_time = np.clip(pred_time, 30.0, 360.0)

    # 铁量-时长比例软约束（训练集 P1-P99 约 2.5-6.5 t/min）
    ratio = pred_iron / np.maximum(pred_time, 1.0)
    low, high = 2.0, 7.5
    mask_low = ratio < low
    mask_high = ratio > high
    pred_time[mask_low] = pred_iron[mask_low] / low
    pred_time[mask_high] = pred_iron[mask_high] / high
    pred_time = np.clip(pred_time, 30.0, 360.0)
    return pred_iron, pred_time


def predict_sequential(
    test_samples: pd.DataFrame,
    iron_model: lgb.Booster,
    time_model: lgb.Booster,
    meta: dict,
    operation: pd.DataFrame,
    burden: pd.DataFrame,
    history: pd.DataFrame,
) -> pd.DataFrame:
    """按时间顺序推理：每条预测结果追加进 history，供后续样本使用。"""
    feature_cols_iron = meta["feature_cols_iron"]
    feature_cols_time = meta["feature_cols_time"]

    samples = test_samples.sort_values("reference_time").reset_index(drop=True)
    work_history = history.sort_values("reference_time").reset_index(drop=True).copy()

    pred_irons: list[float] = []
    pred_times: list[float] = []

    total = len(samples)
    for i, (_, row) in enumerate(samples.iterrows()):
        feats = build_features_for_row(row, work_history, operation, burden)
        x_iron = pd.DataFrame([feats])[feature_cols_iron]
        iron = float(iron_model.predict(x_iron, num_iteration=iron_model.best_iteration)[0])

        feats_time = {**feats, "iron_hint": iron}
        x_time = pd.DataFrame([feats_time])[feature_cols_time]
        time_len = float(time_model.predict(x_time, num_iteration=time_model.best_iteration)[0])

        pred_irons.append(iron)
        pred_times.append(time_len)

        rec = history_record_from_row(row, iron, time_len)
        work_history = pd.concat([work_history, pd.DataFrame([rec])], ignore_index=True)

        if (i + 1) % 200 == 0:
            print(f"  predict: {i + 1}/{total}")

    pred_iron = np.array(pred_irons)
    pred_time = np.array(pred_times)
    pred_iron, pred_time = _postprocess(pred_iron, pred_time)

    result = samples[["sample_id"]].copy()
    result["pred_tap_iron"] = pred_iron
    result["pred_tap_time_len"] = pred_time
    return result


def run_predict(test_key: str = "test_a", output_name: str = "result.csv") -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading models...")
    iron_model, time_model, meta = _load_models()

    print("Loading data...")
    test_samples = load_test_samples(test_key)
    history = build_base_history()
    operation = load_operation_hourly()
    burden = load_burden_change()

    print(f"Predicting {len(test_samples)} samples ({test_key}), sequential mode...")
    result = predict_sequential(
        test_samples, iron_model, time_model, meta, operation, burden, history
    )

    out_path = OUTPUT_DIR / output_name
    result.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nResult saved: {out_path}")
    print(result.describe().round(2))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict BF tap iron/time for test set")
    parser.add_argument("--test", default="test_a", choices=["test_a", "test_b"], help="Test set key")
    parser.add_argument("--output", default="result.csv", help="Output filename under outputs/")
    args = parser.parse_args()

    run_predict(test_key=args.test, output_name=args.output)


if __name__ == "__main__":
    main()
