"""Unit and integration tests for Stage 4 (monitoring, retraining, promotion, holdout)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mp258.monitor import compute_all_psi, compute_mae_by_group, compute_psi
from mp258.retrain import should_promote, split_later_by_date


def test_compute_psi_identical_vs_shifted() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(loc=10.0, scale=2.0, size=300)
    same = rng.normal(loc=10.0, scale=2.0, size=300)
    shifted = rng.normal(loc=16.0, scale=2.0, size=300)

    psi_same = compute_psi(base, same, bins=10)
    psi_shifted = compute_psi(base, shifted, bins=10)

    assert psi_same >= 0.0
    assert psi_shifted > psi_same
    assert psi_shifted > 0.5


def test_compute_all_psi_returns_all_numeric_columns() -> None:
    df1 = pd.DataFrame({"a": np.linspace(0, 10, 50), "b": np.linspace(1, 5, 50)})
    df2 = pd.DataFrame({"a": np.linspace(5, 15, 50), "b": np.linspace(1, 5, 50)})
    res = compute_all_psi(df1, df2, ["a", "b"], bins=10)
    assert set(res.keys()) == {"a", "b"}
    assert res["a"] > res["b"]


def test_compute_mae_by_group() -> None:
    class _ConstantModel:
        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.full(len(X), 100.0)

    df = pd.DataFrame(
        {
            "distance_km": [1.0, 2.0, 3.0, 4.0],
            "zone": ["Market", "Market", "Outskirts", "Outskirts"],
            "fare_rs": [102.0, 98.0, 120.0, 80.0],
        }
    )
    maes = compute_mae_by_group(_ConstantModel(), df, ["distance_km"], "fare_rs", "zone")
    assert maes["Market"] == pytest.approx(2.0)
    assert maes["Outskirts"] == pytest.approx(20.0)


def test_split_later_by_date_and_promotion_rule() -> None:
    df = pd.DataFrame(
        {
            "date": ["2026-08-10", "2026-07-01", "2026-07-15", "2026-08-20", "2026-07-05",
                     "2026-08-01", "2026-07-20", "2026-08-05", "2026-07-10", "2026-08-25"],
            "val": list(range(10)),
        }
    )
    train_70, check_30 = split_later_by_date(df, date_col="date", train_frac=0.7)
    assert len(train_70) == 7
    assert len(check_30) == 3
    assert train_70["date"].max() <= check_30["date"].min()

    assert should_promote(100.0, 95.0, min_improvement=0.05) is True
    assert should_promote(100.0, 94.0, min_improvement=0.05) is True
    assert should_promote(100.0, 95.1, min_improvement=0.05) is False
