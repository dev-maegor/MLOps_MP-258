"""Data cleaning functions for MP258 training data."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from mp258.config import load_params


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows and reset the index."""
    return df.drop_duplicates().reset_index(drop=True)


def fix_unit_mixup(
    df: pd.DataFrame,
    column: str,
    group_col: str,
    group_value: str,
    factor: float,
) -> pd.DataFrame:
    """Divide a column by ``factor`` for rows in ``group_value`` if inflated."""
    cleaned = df.copy()
    mask = cleaned[group_col] == group_value
    if not mask.any() or (~mask).sum() == 0 or factor <= 0:
        return cleaned

    in_median = cleaned.loc[mask, column].median()
    out_median = cleaned.loc[~mask, column].median()
    if pd.notna(in_median) and pd.notna(out_median) and out_median > 0:
        if (in_median / out_median) >= (factor * 0.5):
            cleaned.loc[mask, column] = cleaned.loc[mask, column] / float(factor)
    return cleaned


def fix_target_typos(
    df: pd.DataFrame,
    target_col: str,
    factor: float = 10.0,
) -> pd.DataFrame:
    """Fix upper-tail target values typed with an extra trailing zero."""
    cleaned = df.copy()
    if target_col not in cleaned.columns or factor <= 0:
        return cleaned

    sorted_vals = np.sort(cleaned[target_col].dropna().to_numpy())
    if len(sorted_vals) < 10:
        return cleaned

    start_idx = int(0.95 * len(sorted_vals))
    diffs = np.diff(sorted_vals)
    median_val = float(np.median(sorted_vals))

    for idx in range(start_idx, len(diffs)):
        if float(diffs[idx]) > 0.5 * median_val:
            cutoff_idx = idx + 1
            typo_vals = sorted_vals[cutoff_idx:]
            normal_max = float(sorted_vals[cutoff_idx - 1])
            if np.all(typo_vals > normal_max * 1.5):
                cutoff_val = float(sorted_vals[cutoff_idx])
                mask = cleaned[target_col] >= cutoff_val
                cleaned.loc[mask, target_col] = cleaned.loc[mask, target_col] / float(factor)
                break
    return cleaned


def normalize_spelling_variants(
    df: pd.DataFrame,
    column: str,
    mapping: dict[str, str],
) -> pd.DataFrame:
    """Normalize whitespace, casing, punctuation, and aliases in a text column."""
    cleaned = df.copy()
    if column not in cleaned.columns:
        return cleaned

    normalized = cleaned[column].astype(str).str.strip().str.lower().str.rstrip(".")
    cleaned[column] = normalized.map(lambda val: mapping.get(val, val))
    return cleaned


def drop_stuck_sensor_window(
    df: pd.DataFrame,
    date_col: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Exclude rows falling inside a known stuck-sensor date range (inclusive)."""
    if date_col not in df.columns:
        return df.copy()
    mask = (df[date_col] >= start_date) & (df[date_col] <= end_date)
    return df.loc[~mask].reset_index(drop=True)


def clean_train_data(
    df: pd.DataFrame,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Apply all configured cleaning steps to a raw training DataFrame."""
    cfg = params if params is not None else load_params()
    schema_cfg = cfg["schema"]
    clean_cfg = cfg["cleaning"]

    cleaned = remove_duplicates(df)

    unit_cfg = clean_cfg.get("unit_mixup")
    if unit_cfg:
        cleaned = fix_unit_mixup(
            cleaned,
            column=unit_cfg["column"],
            group_col=schema_cfg["group_col"],
            group_value=unit_cfg["group_value"],
            factor=float(unit_cfg["factor"]),
        )

    typo_cfg = clean_cfg.get("target_typos")
    if typo_cfg and schema_cfg["target_col"] in cleaned.columns:
        cleaned = fix_target_typos(
            cleaned,
            target_col=schema_cfg["target_col"],
            factor=float(typo_cfg["factor"]),
        )

    spell_cfg = clean_cfg.get("spelling_variants")
    if spell_cfg:
        cleaned = normalize_spelling_variants(
            cleaned,
            column=spell_cfg["column"],
            mapping=spell_cfg["mapping"],
        )

    stuck_cfg = clean_cfg.get("stuck_sensor")
    if stuck_cfg:
        cleaned = drop_stuck_sensor_window(
            cleaned,
            date_col=schema_cfg["date_col"],
            start_date=str(stuck_cfg["start_date"]),
            end_date=str(stuck_cfg["end_date"]),
        )

    return cleaned
