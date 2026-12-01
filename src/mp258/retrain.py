"""Stage 4 retraining, promotion rule evaluation, and holdout prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score

from mp258.clean import clean_train_data
from mp258.config import load_params
from mp258.train import build_estimator, build_pipeline, compute_file_sha256


def split_later_by_date(
    later_df: pd.DataFrame,
    date_col: str = "date",
    train_frac: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort ``later_df`` by ``date_col`` and split into first 70% / last 30%."""
    sorted_df = later_df.sort_values(date_col, kind="mergesort").reset_index(drop=True)
    split_idx = int(len(sorted_df) * train_frac)
    return sorted_df.iloc[:split_idx].copy(), sorted_df.iloc[split_idx:].copy()


def should_promote(mae_v1: float, mae_v2: float, min_improvement: float = 0.05) -> bool:
    """Return True iff v2 MAE is at least ``min_improvement`` (5%) lower than v1."""
    if mae_v1 <= 0:
        return False
    return mae_v2 <= mae_v1 * (1.0 - min_improvement)


def retrain_v2(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Retrain v2 on cleaned train + first 70% of later, compare on last 30%, and apply promotion rule."""
    params = load_params(params_path)
    data_cfg = params["data"]
    schema_cfg = params["schema"]
    train_cfg = params["training"]
    mlflow_cfg = params["mlflow"]

    raw_train_path = Path(data_cfg["raw_train"])
    data_sha256 = compute_file_sha256(raw_train_path)
    clean_train = clean_train_data(pd.read_csv(raw_train_path), params)
    later_df = pd.read_csv(data_cfg["raw_later"])

    date_col = schema_cfg["date_col"]
    target_col = schema_cfg["target_col"]
    numeric_features = list(schema_cfg["numeric_features"])
    categorical_features = list(schema_cfg["categorical_features"])
    feature_cols = numeric_features + categorical_features

    later_train_70, later_check_30 = split_later_by_date(later_df, date_col=date_col, train_frac=0.7)
    combined_train = pd.concat([clean_train, later_train_70], ignore_index=True)

    X_train = combined_train[feature_cols]
    y_train = combined_train[target_col]
    X_check = later_check_30[feature_cols]
    y_check = later_check_30[target_col]

    model_output_path = Path(train_cfg["model_output_path"])
    v1_model = joblib.load(model_output_path)
    mae_v1_check = float(mean_absolute_error(y_check, v1_model.predict(X_check)))

    cv_folds = int(train_cfg.get("cv_folds", 5))
    random_state = int(train_cfg.get("random_state", 42))
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    best_cand: dict[str, Any] | None = None
    best_v2_pipeline = None

    for candidate in train_cfg["candidates"]:
        cand_name = candidate["name"]
        model_type = candidate["model_type"]
        model_params = dict(candidate.get("params", {}))
        estimator = build_estimator(model_type, model_params)
        pipeline = build_pipeline(numeric_features, categorical_features, estimator)
        cv_scores = -cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error"
        )
        mae_cv = float(cv_scores.mean())
        pipeline.fit(X_train, y_train)
        if best_cand is None or mae_cv < best_cand["mae_cv"]:
            best_cand = {
                "model_name": cand_name,
                "model_type": model_type,
                "model_params": model_params,
                "mae_cv": mae_cv,
            }
            best_v2_pipeline = pipeline

    assert best_cand is not None and best_v2_pipeline is not None
    mae_v2_check = float(mean_absolute_error(y_check, best_v2_pipeline.predict(X_check)))
    promote = should_promote(mae_v1_check, mae_v2_check, min_improvement=0.05)
    decision = "promote" if promote else "keep"

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    retrain_exp_name = mlflow_cfg.get("retrain_experiment_name", mlflow_cfg["experiment_name"])
    client = MlflowClient(tracking_uri=mlflow_cfg["tracking_uri"])
    if client.get_experiment_by_name(retrain_exp_name) is None:
        artifact_dir = Path("mlruns/v2").resolve()
        artifact_dir.mkdir(parents=True, exist_ok=True)
        client.create_experiment(retrain_exp_name, artifact_location=artifact_dir.as_uri())
    mlflow.set_experiment(retrain_exp_name)

    with mlflow.start_run(run_name=f"v2_{best_cand['model_name']}") as run:
        mlflow.log_param("stage", "retrain_v2")
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_name", best_cand["model_name"])
        mlflow.log_param("model_type", best_cand["model_type"])
        mlflow.log_param("n_train_rows", len(combined_train))
        mlflow.log_param("n_check_rows", len(later_check_30))
        mlflow.log_param("decision", decision)
        for p_key, p_val in best_cand["model_params"].items():
            mlflow.log_param(p_key, p_val)

        mlflow.log_metric("mae_cv", best_cand["mae_cv"])
        mlflow.log_metric("mae_v1_check", mae_v1_check)
        mlflow.log_metric("mae_v2_check", mae_v2_check)

        mlflow.sklearn.log_model(
            sk_model=best_v2_pipeline,
            name="model",
            serialization_format="cloudpickle",
            input_example=X_train.head(3),
        )
        v2_run_id = run.info.run_id

    registered_model_name = mlflow_cfg["registered_model_name"]
    registered = mlflow.register_model(
        model_uri=f"runs:/{v2_run_id}/model",
        name=registered_model_name,
    )
    v2_version = int(registered.version)

    client = MlflowClient(tracking_uri=mlflow_cfg["tracking_uri"])
    if promote:
        client.set_registered_model_alias(
            name=registered_model_name,
            alias="champion",
            version=str(v2_version),
        )
        joblib.dump(best_v2_pipeline, model_output_path)
        champion_version = v2_version
    else:
        champion_info = client.get_model_version_by_alias(registered_model_name, "champion")
        champion_version = int(champion_info.version)

    return {
        "v2_run_id": v2_run_id,
        "v2_version": v2_version,
        "v2_model_name": best_cand["model_name"],
        "mae_v1_on_check": round(mae_v1_check, 4),
        "mae_v2_on_check": round(mae_v2_check, 4),
        "decision": decision,
        "champion_version": champion_version,
    }


def predict_holdout(
    params_path: str | Path = "params.yaml",
    output_path: str | Path = "predictions/holdout_predictions.csv",
) -> Path:
    """Generate holdout predictions using the @champion model."""
    params = load_params(params_path)
    data_cfg = params["data"]
    schema_cfg = params["schema"]
    train_cfg = params["training"]

    id_col = schema_cfg["id_col"]
    feature_cols = list(schema_cfg["numeric_features"]) + list(schema_cfg["categorical_features"])

    holdout_df = pd.read_csv(data_cfg["holdout_features"])
    champion_model = joblib.load(train_cfg["model_output_path"])
    preds = champion_model.predict(holdout_df[feature_cols])

    out_df = pd.DataFrame(
        {
            "record_id": holdout_df[id_col],
            "prediction": preds,
        }
    )
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_file, index=False)
    return out_file


def main() -> None:
    """CLI entry point for Stage 4 retraining and holdout prediction."""
    retrain_result = retrain_v2()
    holdout_file = predict_holdout()
    retrain_result["holdout_predictions_path"] = str(holdout_file)
    print(json.dumps(retrain_result, indent=2))


if __name__ == "__main__":
    main()
