"""Data quality audit for the seven problem types in train.csv."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from mp258.config import load_params


def check_leaking_column(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: str,
) -> dict[str, Any]:
    """Detect any post-event leaking feature missing from holdout_features.csv."""
    extra_cols = sorted((set(train_df.columns) - set(holdout_df.columns)) - {target_col})
    if extra_cols:
        return {"present": True, "column": extra_cols[0]}

    numeric_cols = [
        c for c in train_df.select_dtypes(include=[np.number]).columns if c != target_col
    ]
    if numeric_cols:
        corrs = train_df[numeric_cols].corrwith(train_df[target_col]).abs()
        leaking = corrs[corrs >= 0.99]
        if not leaking.empty:
            return {"present": True, "column": str(leaking.idxmax())}

    return {"present": False, "column": None}


def check_unit_mixup(
    train_df: pd.DataFrame,
    group_col: str,
    numeric_cols: list[str],
    candidate_factors: list[int] | None = None,
) -> dict[str, Any]:
    """Find a numeric column recorded in another unit for one group value."""
    factors = candidate_factors or [10, 12, 60, 100, 1000]
    best_match: dict[str, Any] | None = None
    best_rel_err = float("inf")

    for col in numeric_cols:
        for group_val in sorted(train_df[group_col].dropna().unique()):
            in_group = train_df.loc[train_df[group_col] == group_val, col].median()
            out_group = train_df.loc[train_df[group_col] != group_val, col].median()
            if out_group == 0 or pd.isna(in_group) or pd.isna(out_group):
                continue

            ratio = in_group / out_group
            for factor in factors:
                rel_err = abs(ratio - factor) / factor
                if rel_err < 0.15 and rel_err < best_rel_err:
                    best_rel_err = rel_err
                    best_match = {
                        "present": True,
                        "column": col,
                        "group_value": str(group_val),
                        "factor": int(factor),
                    }

    if best_match is not None:
        return best_match
    return {"present": False, "column": None, "group_value": None, "factor": None}


def check_sentinel_value(
    train_df: pd.DataFrame,
    numeric_cols: list[str],
) -> dict[str, Any]:
    """Detect repeated sentinel placeholder values such as -1, -999, 999, or 9999."""
    known_sentinels = {-9999, -999, -99, -1, 999, 9999, 99999}
    for col in numeric_cols:
        vc = train_df[col].value_counts()
        for val, count in vc.items():
            if count >= 5 and float(val) in known_sentinels:
                sentinel_val = int(val) if float(val).is_integer() else float(val)
                return {
                    "present": True,
                    "column": col,
                    "value": sentinel_val,
                    "count": int(count),
                }
    return {"present": False, "column": None, "value": None, "count": None}


def check_duplicate_rows(train_df: pd.DataFrame) -> dict[str, Any]:
    """Count exact duplicate rows in train.csv."""
    dup_count = int(train_df.duplicated().sum())
    return {
        "present": dup_count > 0,
        "count": dup_count if dup_count > 0 else None,
    }


def check_stuck_sensor(
    train_df: pd.DataFrame,
    date_col: str,
    feature_cols: list[str],
    min_days: int = 7,
) -> dict[str, Any]:
    """Detect a feature whose reading stays constant across a long run of days."""
    best: tuple[int, str, str, str] | None = None

    for col in feature_cols:
        daily = (
            train_df.groupby(date_col, sort=True)[col]
            .agg(nunique="nunique", first="first")
            .reset_index()
        )
        is_const = daily["nunique"] == 1
        run_id = (~is_const | (daily["first"] != daily["first"].shift())).cumsum()

        for _, grp in daily[is_const].groupby(run_id[is_const]):
            n_days = len(grp)
            if n_days >= min_days and (best is None or n_days > best[0]):
                best = (
                    n_days,
                    col,
                    str(grp[date_col].iloc[0]),
                    str(grp[date_col].iloc[-1]),
                )

    if best is not None:
        return {
            "present": True,
            "column": best[1],
            "start_date": best[2],
            "end_date": best[3],
        }
    return {"present": False, "column": None, "start_date": None, "end_date": None}


def check_target_typos(
    train_df: pd.DataFrame,
    target_col: str,
) -> dict[str, Any]:
    """Detect target values typed with an extra trailing zero (10x too large)."""
    sorted_vals = np.sort(train_df[target_col].dropna().to_numpy())
    if len(sorted_vals) < 10:
        return {"present": False, "count": None}

    q99_idx = int(0.95 * len(sorted_vals))
    diffs = np.diff(sorted_vals)
    median_val = float(np.median(sorted_vals))

    # Locate the first large gap in the upper tail separating normal fares from 10x typos.
    for idx in range(q99_idx, len(diffs)):
        if float(diffs[idx]) > 0.5 * median_val:
            cutoff_idx = idx + 1
            typo_vals = sorted_vals[cutoff_idx:]
            normal_max = float(sorted_vals[cutoff_idx - 1])
            if np.all(typo_vals > normal_max * 1.5):
                return {"present": True, "count": int(len(typo_vals))}

    return {"present": False, "count": None}


def check_spelling_variants(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    categorical_cols: list[str],
) -> dict[str, Any]:
    """Detect a text column with dirty spelling variants compared to later.csv."""
    for col in categorical_cols:
        train_levels = int(train_df[col].nunique(dropna=True))
        later_levels = int(later_df[col].nunique(dropna=True))
        if train_levels > later_levels:
            return {
                "present": True,
                "column": col,
                "true_levels": later_levels,
            }
    return {"present": False, "column": None, "true_levels": None}


def run_audit(params_path: str = "params.yaml") -> dict[str, Any]:
    """Run all seven data-quality checks using paths and settings from params.yaml."""
    params = load_params(params_path)
    data_cfg = params["data"]
    schema_cfg = params["schema"]
    audit_cfg = params["audit"]

    train_df = pd.read_csv(data_cfg["raw_train"])
    later_df = pd.read_csv(data_cfg["raw_later"])
    holdout_df = pd.read_csv(data_cfg["holdout_features"])

    target_col = schema_cfg["target_col"]
    group_col = schema_cfg["group_col"]
    date_col = schema_cfg["date_col"]
    numeric_cols = schema_cfg["numeric_features"]
    categorical_cols = schema_cfg["categorical_features"]

    return {
        "leaking_column": check_leaking_column(train_df, holdout_df, target_col),
        "unit_mixup": check_unit_mixup(
            train_df, group_col, numeric_cols, audit_cfg.get("unit_factors")
        ),
        "sentinel_value": check_sentinel_value(train_df, [*numeric_cols, target_col]),
        "duplicate_rows": check_duplicate_rows(train_df),
        "stuck_sensor": check_stuck_sensor(
            train_df,
            date_col,
            numeric_cols,
            min_days=int(audit_cfg.get("stuck_sensor_min_days", 7)),
        ),
        "target_typos": check_target_typos(train_df, target_col),
        "spelling_variants": check_spelling_variants(
            train_df, later_df, categorical_cols
        ),
    }


def main() -> None:
    """CLI entry point to print the seven data-issue findings as JSON."""
    results = run_audit()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
