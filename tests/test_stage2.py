"""Unit and integration tests for Stage 1/2 (audit, cleaning, and training)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient

from mp258.audit import (
    check_duplicate_rows,
    check_leaking_column,
    check_spelling_variants,
    check_stuck_sensor,
    check_target_typos,
    check_unit_mixup,
)
from mp258.clean import clean_train_data
from mp258.train import train_v1


def _make_synthetic_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build small self-contained DataFrames without reading repository CSVs."""
    rng = np.random.default_rng(7)
    n_rows = 45
    dates = pd.date_range("2026-01-01", periods=n_rows, freq="D").strftime("%Y-%m-%d").tolist()
    zones = ["Market" if i % 3 == 0 else ("Outskirts" if i % 3 == 1 else "Station Area") for i in range(n_rows)]
    bookings = ["street" if i % 3 == 0 else ("stand" if i % 3 == 1 else "app") for i in range(n_rows)]

    distance = rng.uniform(2.0, 20.0, size=n_rows).round(1)
    wait = rng.uniform(12.0, 18.0, size=n_rows).round(1)
    passengers = rng.integers(1, 5, size=n_rows)
    hour = rng.integers(6, 23, size=n_rows)
    luggage = rng.integers(0, 4, size=n_rows)
    fuel = rng.uniform(95.0, 108.0, size=n_rows).round(2)
    fare = (30 + 10 * distance + 1.5 * wait + 8 * passengers + 0.5 * fuel).round(0)

    train_df = pd.DataFrame(
        {
            "record_id": [f"R{i:04d}" for i in range(n_rows)],
            "date": dates,
            "distance_km": distance,
            "wait_min": wait,
            "passengers": passengers,
            "hour": hour,
            "luggage_bags": luggage,
            "fuel_price_rs": fuel,
            "booking": bookings,
            "zone": zones,
            "fare_rs": fare,
        }
    )

    later_df = train_df.iloc[:15].copy()
    holdout_df = train_df.drop(columns=["fare_rs"]).iloc[:10].copy()

    # Inject the five issues found in MP258:
    # 1. Unit mixup (seconds instead of minutes in Market)
    train_df.loc[train_df["zone"] == "Market", "wait_min"] *= 60.0
    # 2. Stuck sensor for 8 consecutive days
    train_df.loc[5:12, "passengers"] = 2
    # 3. Spelling variants
    train_df.loc[0, "booking"] = "str."
    train_df.loc[1, "booking"] = "STAND "
    train_df.loc[2, "booking"] = " app."
    # 4. Target typos (10x too large)
    train_df.loc[3, "fare_rs"] *= 10
    train_df.loc[4, "fare_rs"] *= 10
    # 5. Exact duplicate rows
    train_df = pd.concat([train_df, train_df.iloc[[20, 21]]], ignore_index=True)

    return train_df, later_df, holdout_df


def _make_test_params(
    raw_train_path: Path,
    model_output_path: Path,
    tracking_uri: str,
) -> dict:
    """Create a minimal params dictionary matching params.yaml structure."""
    return {
        "data": {
            "raw_train": str(raw_train_path),
            "raw_later": str(raw_train_path),
            "holdout_features": str(raw_train_path),
        },
        "schema": {
            "id_col": "record_id",
            "date_col": "date",
            "group_col": "zone",
            "target_col": "fare_rs",
            "numeric_features": [
                "distance_km",
                "wait_min",
                "passengers",
                "hour",
                "luggage_bags",
                "fuel_price_rs",
            ],
            "categorical_features": ["booking", "zone"],
        },
        "cleaning": {
            "unit_mixup": {
                "column": "wait_min",
                "group_value": "Market",
                "factor": 60,
            },
            "stuck_sensor": {
                "start_date": "2026-01-06",
                "end_date": "2026-01-13",
            },
            "target_typos": {"factor": 10},
            "spelling_variants": {
                "column": "booking",
                "mapping": {
                    "str": "street",
                    "street": "street",
                    "sta": "stand",
                    "stand": "stand",
                    "app": "app",
                },
            },
        },
        "training": {
            "cv_folds": 3,
            "random_state": 42,
            "model_output_path": str(model_output_path),
            "candidates": [
                {"name": "ridge_0_1", "model_type": "ridge", "params": {"alpha": 0.1}},
                {"name": "ridge_1_0", "model_type": "ridge", "params": {"alpha": 1.0}},
                {"name": "huber", "model_type": "huber", "params": {"epsilon": 1.35, "max_iter": 300}},
            ],
        },
        "mlflow": {
            "tracking_uri": tracking_uri,
            "experiment_name": "test-mp258-v1",
            "registered_model_name": "test-mp258-model",
        },
    }


def test_audit_detects_injected_issues() -> None:
    """Audit checks should detect unit mixup, duplicates, stuck sensor, typos, and variants."""
    train_df, later_df, holdout_df = _make_synthetic_datasets()
    num_cols = ["distance_km", "wait_min", "passengers", "hour", "luggage_bags", "fuel_price_rs"]

    assert check_leaking_column(train_df, holdout_df, "fare_rs")["present"] is False
    assert check_unit_mixup(train_df, "zone", num_cols)["factor"] == 60
    assert check_duplicate_rows(train_df)["count"] == 2
    assert check_stuck_sensor(train_df, "date", num_cols, min_days=7)["column"] == "passengers"
    assert check_target_typos(train_df, "fare_rs")["count"] == 2
    assert check_spelling_variants(train_df, later_df, ["booking", "zone"])["true_levels"] == 3


def test_clean_train_data_fixes_issues(tmp_path: Path) -> None:
    """Cleaning pipeline should deduplicate, rescale units/typos, normalize spellings, and drop stuck dates."""
    train_df, _, _ = _make_synthetic_datasets()
    params = _make_test_params(
        raw_train_path=tmp_path / "train.csv",
        model_output_path=tmp_path / "model.joblib",
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
    )

    cleaned = clean_train_data(train_df, params)

    # 45 unique rows + 2 duplicates -> 45 rows; minus 8 stuck-sensor days -> 37 rows
    assert len(cleaned) == 37
    assert cleaned.duplicated().sum() == 0
    assert set(cleaned["booking"].unique()) == {"street", "stand", "app"}
    assert cleaned.loc[cleaned["zone"] == "Market", "wait_min"].max() < 30.0
    assert cleaned["fare_rs"].max() < 500.0

    # Idempotency check: running clean_train_data a second time should not alter values
    cleaned_twice = clean_train_data(cleaned, params)
    pd.testing.assert_frame_equal(cleaned, cleaned_twice)


def test_train_v1_logs_mlflow_and_registers_champion(tmp_path: Path, monkeypatch) -> None:
    """Training should log 3+ runs with data_sha256 & MAE, register @champion, and save joblib model."""
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.chdir(tmp_path)

    train_df, _, holdout_df = _make_synthetic_datasets()
    raw_train_path = tmp_path / "train.csv"
    train_df.to_csv(raw_train_path, index=False)

    model_path = tmp_path / "models" / "model.joblib"
    db_path = tmp_path / "mlflow.db"
    params_path = tmp_path / "params.yaml"
    params = _make_test_params(
        raw_train_path=raw_train_path,
        model_output_path=model_path,
        tracking_uri=f"sqlite:///{db_path.as_posix()}",
    )
    params_path.write_text(yaml.safe_dump(params), encoding="utf-8")

    summary = train_v1(params_path)

    assert len(summary["runs"]) == 3
    assert summary["champion_version"] == 1
    assert model_path.exists()
    assert db_path.exists()

    client = MlflowClient(tracking_uri=params["mlflow"]["tracking_uri"])
    exp = client.get_experiment_by_name("test-mp258-v1")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 3
    for run in runs:
        assert run.data.params["data_sha256"] == summary["data_sha256"]
        assert any("mae" in metric_key for metric_key in run.data.metrics)

    champ_mv = client.get_model_version_by_alias("test-mp258-model", "champion")
    assert champ_mv.run_id == summary["best_run_id"]

    loaded_model = joblib.load(model_path)
    feature_cols = params["schema"]["numeric_features"] + params["schema"]["categorical_features"]
    preds = loaded_model.predict(holdout_df[feature_cols])
    assert len(preds) == len(holdout_df)
    assert np.all(np.isfinite(preds))
