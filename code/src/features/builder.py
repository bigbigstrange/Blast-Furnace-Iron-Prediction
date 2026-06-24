"""特征构建总入口。"""
from __future__ import annotations

import pandas as pd

from .burden import build_burden_features
from .history import build_history_features
from .process import build_process_features


def _time_features(row: pd.Series) -> dict[str, float]:
    t = row["reference_time"]
    return {
        "hour_of_day": float(t.hour),
        "day_of_week": float(t.dayofweek),
        "month": float(t.month),
        "day_of_month": float(t.day),
        "is_weekend": float(t.dayofweek >= 5),
    }


def build_features_for_row(
    row: pd.Series,
    history: pd.DataFrame,
    operation: pd.DataFrame,
    burden: pd.DataFrame,
    iron_hint: float | None = None,
) -> dict[str, float]:
    """构造单样本特征。iron_hint 用于时长模型的级联特征（推理时传预测铁量）。"""
    feats: dict[str, float] = {}
    feats.update(build_history_features(row, history))
    feats.update(build_process_features(row, operation))
    feats.update(build_burden_features(row, burden))
    feats.update(_time_features(row))
    if iron_hint is not None:
        feats["iron_hint"] = float(iron_hint)
    return feats


def build_feature_matrix(
    samples: pd.DataFrame,
    history: pd.DataFrame,
    operation: pd.DataFrame,
    burden: pd.DataFrame,
    sequential: bool = False,
    iron_hints: pd.Series | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """
    批量构建特征矩阵。

    sequential=True 时按时间顺序逐条更新 history（测试推理模式）：
    每处理完一条样本，将其真实/预测标签追加进 history。
    """
    samples = samples.sort_values("reference_time").reset_index(drop=True)
    rows: list[dict] = []
    work_history = history.sort_values("reference_time").reset_index(drop=True).copy()

    total = len(samples)
    for i, (_, row) in enumerate(samples.iterrows()):
        hint = None
        if iron_hints is not None:
            hint = iron_hints.iloc[i]

        feats = build_features_for_row(row, work_history, operation, burden, iron_hint=hint)
        feats["sample_id"] = row["sample_id"]
        rows.append(feats)

        if sequential:
            iron = row["tap_iron"] if "tap_iron" in row and pd.notna(row.get("tap_iron")) else hint
            time_len = row["tap_time_len"] if "tap_time_len" in row and pd.notna(row.get("tap_time_len")) else None
            if iron is not None and time_len is not None:
                from ..data_loader import history_record_from_row

                rec = history_record_from_row(row, float(iron), float(time_len))
                work_history = pd.concat([work_history, pd.DataFrame([rec])], ignore_index=True)

        if show_progress and (i + 1) % 500 == 0:
            print(f"  features: {i + 1}/{total}")

    feature_df = pd.DataFrame(rows)
    # 保持与 samples 相同顺序（已按 reference_time 排序）
    return feature_df
