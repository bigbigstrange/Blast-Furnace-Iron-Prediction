"""LightGBM 模型训练与本地时间切分验证。"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    EARLY_STOPPING_ROUNDS,
    LGB_IRON_PARAMS,
    LGB_TIME_PARAMS,
    MODEL_DIR,
    NUM_BOOST_ROUND,
    OUTPUT_DIR,
    VAL_START,
)
from .data_loader import (
    build_base_history,
    load_burden_change,
    load_operation_hourly,
    load_train_samples,
)
from .features import build_feature_matrix
from .metrics import print_metrics, score_main


META_COLS = {"sample_id"}
TARGET_IRON = "tap_iron"
TARGET_TIME = "tap_time_len"


def _get_feature_cols(df: pd.DataFrame, include_iron_hint: bool = False) -> list[str]:
    exclude = META_COLS | {TARGET_IRON, TARGET_TIME}
    if not include_iron_hint:
        exclude.add("iron_hint")
    cols = [c for c in df.columns if c not in exclude]
    return cols


def _prepare_xy(
    feature_df: pd.DataFrame,
    samples: pd.DataFrame,
    target: str,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.Series]:
    merged = feature_df.merge(samples[["sample_id", target]], on="sample_id", how="left")
    x = merged[feature_cols].copy()
    y = merged[target]
    return x, y


def train_lgb(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    params: dict,
) -> lgb.Booster:
    train_set = lgb.Dataset(x_train, label=y_train)
    val_set = lgb.Dataset(x_val, label=y_val, reference=train_set)

    callbacks = [
        lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=True),
        lgb.log_evaluation(period=100),
    ]

    model = lgb.train(
        params,
        train_set,
        num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[train_set, val_set],
        valid_names=["train", "val"],
        callbacks=callbacks,
    )
    return model


def run_training(val_start: str = VAL_START, save: bool = True) -> dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    samples = load_train_samples()
    history = build_base_history()
    operation = load_operation_hourly()
    burden = load_burden_change()

    print("Building features (non-sequential for training)...")
    feature_df = build_feature_matrix(
        samples,
        history,
        operation,
        burden,
        sequential=False,
    )

    feature_cols_iron = _get_feature_cols(feature_df, include_iron_hint=False)

    # 时间切分
    train_mask = samples["reference_time"] < pd.Timestamp(val_start)
    val_mask = ~train_mask

    train_samples = samples[train_mask].sort_values("reference_time")
    val_samples = samples[val_mask].sort_values("reference_time")

    train_ids = set(train_samples["sample_id"])
    val_ids = set(val_samples["sample_id"])

    feat_train = feature_df[feature_df["sample_id"].isin(train_ids)]
    feat_val = feature_df[feature_df["sample_id"].isin(val_ids)]

    print(f"Train: {len(train_samples)}, Val: {len(val_samples)} (val_start={val_start})")

    # ---- 出铁量模型 ----
    x_iron_train, y_iron_train = _prepare_xy(feat_train, train_samples, TARGET_IRON, feature_cols_iron)
    x_iron_val, y_iron_val = _prepare_xy(feat_val, val_samples, TARGET_IRON, feature_cols_iron)

    print("\nTraining iron model...")
    iron_model = train_lgb(x_iron_train, y_iron_train, x_iron_val, y_iron_val, LGB_IRON_PARAMS)

    pred_iron_val = iron_model.predict(x_iron_val, num_iteration=iron_model.best_iteration)

    # ---- 出铁时长模型（级联：加入 iron_hint）----
    feat_train_time = feat_train.copy()
    feat_val_time = feat_val.copy()
    feat_train_time["iron_hint"] = train_samples.set_index("sample_id").loc[feat_train_time["sample_id"], TARGET_IRON].values
    feat_val_time["iron_hint"] = pred_iron_val

    feature_cols_time = _get_feature_cols(feat_train_time, include_iron_hint=True)

    x_time_train, y_time_train = _prepare_xy(feat_train_time, train_samples, TARGET_TIME, feature_cols_time)
    x_time_val, y_time_val = _prepare_xy(feat_val_time, val_samples, TARGET_TIME, feature_cols_time)

    print("\nTraining time model...")
    time_model = train_lgb(x_time_train, y_time_train, x_time_val, y_time_val, LGB_TIME_PARAMS)

    pred_time_val = time_model.predict(x_time_val, num_iteration=time_model.best_iteration)

    metrics = score_main(y_iron_val, pred_iron_val, y_time_val, pred_time_val)
    print_metrics(metrics, title=f"Validation (>={val_start})")

    # ---- 全量重训（用于提交）----
    print("\nRetraining on full dataset for submission...")
    all_samples = samples.sort_values("reference_time")
    feat_all = feature_df.copy()

    x_iron_all, y_iron_all = _prepare_xy(feat_all, all_samples, TARGET_IRON, feature_cols_iron)
    iron_full = lgb.train(
        LGB_IRON_PARAMS,
        lgb.Dataset(x_iron_all, label=y_iron_all),
        num_boost_round=max(iron_model.best_iteration, 50),
    )

    feat_all_time = feat_all.copy()
    feat_all_time["iron_hint"] = all_samples.set_index("sample_id").loc[feat_all_time["sample_id"], TARGET_IRON].values
    feature_cols_time = _get_feature_cols(feat_all_time, include_iron_hint=True)
    x_time_all, y_time_all = _prepare_xy(feat_all_time, all_samples, TARGET_TIME, feature_cols_time)
    time_full = lgb.train(
        LGB_TIME_PARAMS,
        lgb.Dataset(x_time_all, label=y_time_all),
        num_boost_round=max(time_model.best_iteration, 50),
    )

    iron_model = iron_full
    time_model = time_full

    imp_iron = pd.DataFrame(
        {"feature": feature_cols_iron, "importance": iron_model.feature_importance(importance_type="gain")}
    ).sort_values("importance", ascending=False)
    imp_time = pd.DataFrame(
        {"feature": feature_cols_time, "importance": time_model.feature_importance(importance_type="gain")}
    ).sort_values("importance", ascending=False)

    imp_iron.to_csv(OUTPUT_DIR / "feature_importance_iron.csv", index=False)
    imp_time.to_csv(OUTPUT_DIR / "feature_importance_time.csv", index=False)

    print("\nTop-10 iron features:")
    print(imp_iron.head(10).to_string(index=False))
    print("\nTop-10 time features:")
    print(imp_time.head(10).to_string(index=False))

    if save:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        with open(MODEL_DIR / "iron_model.pkl", "wb") as f:
            pickle.dump(iron_model, f)
        with open(MODEL_DIR / "time_model.pkl", "wb") as f:
            pickle.dump(time_model, f)

        # LightGBM 原生 txt 在部分中文路径下可能写入失败，pickle 为主存储
        try:
            iron_model.save_model(str(MODEL_DIR / "lgb_iron.txt"))
            time_model.save_model(str(MODEL_DIR / "lgb_time.txt"))
        except Exception as exc:
            print(f"Warning: could not save LightGBM txt models ({exc}), using pickle only.")

        meta = {
            "feature_cols_iron": feature_cols_iron,
            "feature_cols_time": feature_cols_time,
            "val_start": val_start,
            "metrics": metrics,
            "iron_best_iteration": iron_model.best_iteration,
            "time_best_iteration": time_model.best_iteration,
        }
        with open(MODEL_DIR / "model_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(f"\nModels saved to {MODEL_DIR}")

    return {
        "iron_model": iron_model,
        "time_model": time_model,
        "metrics": metrics,
        "feature_cols_iron": feature_cols_iron,
        "feature_cols_time": feature_cols_time,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM baseline for BF tap prediction")
    parser.add_argument("--val-start", default=VAL_START, help="Validation split start date (YYYY-MM-DD)")
    parser.add_argument("--no-save", action="store_true", help="Do not save models")
    args = parser.parse_args()

    run_training(val_start=args.val_start, save=not args.no_save)


if __name__ == "__main__":
    main()
