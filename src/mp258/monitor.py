"""Drift (PSI) and per-group MAE monitoring for MP258."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from mp258.clean import clean_train_data
from mp258.config import load_params


def compute_psi(
    expected: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between expected and actual arrays."""
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)
    exp_arr = exp_arr[~np.isnan(exp_arr)]
    act_arr = act_arr[~np.isnan(act_arr)]

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    raw_edges = np.quantile(exp_arr, quantiles)
    edges = np.unique(raw_edges)
    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(len(exp_arr), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(act_arr), 1), eps, None)

    exp_pct = exp_pct / exp_pct.sum()
    act_pct = act_pct / act_pct.sum()

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 6)


def compute_all_psi(
    train_clean_df: pd.DataFrame,
    later_df: pd.DataFrame,
    numeric_features: list[str],
    bins: int = 10,
) -> dict[str, float]:
    """Compute PSI for each numeric feature between cleaned train and later data."""
    return {
        col: compute_psi(train_clean_df[col], later_df[col], bins=bins)
        for col in numeric_features
    }


def compute_mae_by_group(
    model: Any,
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    group_col: str,
) -> dict[str, float]:
    """Compute MAE separately for each unique value of ``group_col``."""
    preds = model.predict(df[feature_cols])
    scored = df[[group_col, target_col]].copy()
    scored["_pred"] = preds

    mae_by_group: dict[str, float] = {}
    for group_val, group_df in scored.groupby(group_col, sort=False):
        mae_val = float(mean_absolute_error(group_df[target_col], group_df["_pred"]))
        mae_by_group[str(group_val)] = round(mae_val, 4)
    return mae_by_group


def run_monitoring(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Run Stage 4 drift and group-MAE monitoring on train.csv vs later.csv."""
    params = load_params(params_path)
    data_cfg = params["data"]
    schema_cfg = params["schema"]
    train_cfg = params["training"]

    raw_train = pd.read_csv(data_cfg["raw_train"])
    clean_train = clean_train_data(raw_train, params)
    later_df = pd.read_csv(data_cfg["raw_later"])

    numeric_features = list(schema_cfg["numeric_features"])
    categorical_features = list(schema_cfg["categorical_features"])
    feature_cols = numeric_features + categorical_features
    target_col = schema_cfg["target_col"]
    group_col = schema_cfg["group_col"]

    psi_map = compute_all_psi(clean_train, later_df, numeric_features, bins=10)
    most_drifted = max(psi_map, key=psi_map.get)

    v1_model = joblib.load(train_cfg["model_output_path"])
    mae_by_group = compute_mae_by_group(
        v1_model, later_df, feature_cols, target_col, group_col
    )
    worst_served_group = max(mae_by_group, key=mae_by_group.get)

    return {
        "psi": psi_map,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served_group,
    }


def main() -> None:
    """CLI entry point for Stage 4 monitoring."""
    result = run_monitoring()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
