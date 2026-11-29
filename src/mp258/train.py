"""Model training, MLflow tracking, and champion registration for MP258 v1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mp258.clean import clean_train_data
from mp258.config import load_params

ESTIMATOR_REGISTRY = {
    "ridge": Ridge,
    "huber": HuberRegressor,
    "gbr": GradientBoostingRegressor,
    "random_forest": RandomForestRegressor,
}


def compute_file_sha256(path: str | Path) -> str:
    """Compute the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_estimator(model_type: str, model_params: dict[str, Any]) -> Any:
    """Instantiate a scikit-learn regressor from its registry key and params."""
    if model_type not in ESTIMATOR_REGISTRY:
        supported = ", ".join(sorted(ESTIMATOR_REGISTRY))
        raise ValueError(f"Unsupported model_type '{model_type}'. Expected one of: {supported}")
    return ESTIMATOR_REGISTRY[model_type](**model_params)


def build_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    estimator: Any,
) -> Pipeline:
    """Create a preprocessing + regression scikit-learn Pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def train_v1(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Clean train.csv, run MLflow experiments, and register the @champion v1 model."""
    params = load_params(params_path)
    data_cfg = params["data"]
    schema_cfg = params["schema"]
    train_cfg = params["training"]
    mlflow_cfg = params["mlflow"]

    raw_train_path = Path(data_cfg["raw_train"])
    data_sha256 = compute_file_sha256(raw_train_path)
    raw_df = pd.read_csv(raw_train_path)
    clean_df = clean_train_data(raw_df, params)

    numeric_features = list(schema_cfg["numeric_features"])
    categorical_features = list(schema_cfg["categorical_features"])
    feature_cols = numeric_features + categorical_features
    target_col = schema_cfg["target_col"]

    X = clean_df[feature_cols]
    y = clean_df[target_col]

    cv_folds = int(train_cfg.get("cv_folds", 5))
    random_state = int(train_cfg.get("random_state", 42))
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    best_result: dict[str, Any] | None = None
    best_pipeline: Pipeline | None = None
    run_summaries: list[dict[str, Any]] = []

    for candidate in train_cfg["candidates"]:
        cand_name = candidate["name"]
        model_type = candidate["model_type"]
        model_params = dict(candidate.get("params", {}))

        estimator = build_estimator(model_type, model_params)
        pipeline = build_pipeline(numeric_features, categorical_features, estimator)

        cv_scores = -cross_val_score(
            pipeline,
            X,
            y,
            cv=cv,
            scoring="neg_mean_absolute_error",
        )
        mae_cv = float(cv_scores.mean())

        pipeline.fit(X, y)
        mae_train = float(mean_absolute_error(y, pipeline.predict(X)))

        with mlflow.start_run(run_name=cand_name) as run:
            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_param("model_name", cand_name)
            mlflow.log_param("model_type", model_type)
            mlflow.log_param("n_raw_rows", len(raw_df))
            mlflow.log_param("n_clean_rows", len(clean_df))
            mlflow.log_param("cv_folds", cv_folds)
            for p_key, p_val in model_params.items():
                mlflow.log_param(p_key, p_val)

            mlflow.log_metric("mae_cv", mae_cv)
            mlflow.log_metric("mae_train", mae_train)

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="cloudpickle",
                input_example=X.head(3),
            )

            summary = {
                "run_id": run.info.run_id,
                "model_name": cand_name,
                "model_type": model_type,
                "mae_cv": mae_cv,
                "mae_train": mae_train,
            }
            run_summaries.append(summary)

            if best_result is None or mae_cv < best_result["mae_cv"]:
                best_result = summary
                best_pipeline = pipeline

    if best_result is None or best_pipeline is None:
        raise RuntimeError("No candidate models were configured under training.candidates.")

    registered_model_name = mlflow_cfg["registered_model_name"]
    model_uri = f"runs:/{best_result['run_id']}/model"
    registered = mlflow.register_model(model_uri=model_uri, name=registered_model_name)

    client = MlflowClient(tracking_uri=mlflow_cfg["tracking_uri"])
    client.set_registered_model_alias(
        name=registered_model_name,
        alias="champion",
        version=registered.version,
    )

    model_output_path = Path(train_cfg["model_output_path"])
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_output_path)

    return {
        "experiment_name": mlflow_cfg["experiment_name"],
        "best_run_id": best_result["run_id"],
        "registered_model_name": registered_model_name,
        "champion_version": int(registered.version),
        "best_model_name": best_result["model_name"],
        "best_mae_cv": best_result["mae_cv"],
        "data_sha256": data_sha256,
        "model_output_path": str(model_output_path),
        "runs": run_summaries,
    }


def main() -> None:
    """CLI entry point to run Stage 2 v1 training."""
    result = train_v1()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
