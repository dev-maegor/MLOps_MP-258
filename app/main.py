"""FastAPI inference service for MP258 Auto-Rickshaw Fare (Surat)."""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml
from fastapi import FastAPI
from pydantic import BaseModel, Field


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_data = getattr(record, "extra_data", None)
        if isinstance(extra_data, dict):
            payload.update(extra_data)
        return json.dumps(payload)


class _StdoutHandler(logging.StreamHandler):
    """StreamHandler that always writes to the current sys.stdout."""

    @property
    def stream(self) -> Any:
        return sys.stdout

    @stream.setter
    def stream(self, _value: Any) -> None:
        pass


def _configure_logger() -> logging.Logger:
    """Configure stdout-only JSON logger for the prediction service."""
    logger = logging.getLogger("mp258.api")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = _StdoutHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    return logger


logger = _configure_logger()


def _resolve_model_path(params_path: str | Path = "params.yaml") -> Path:
    """Read the champion model path from params.yaml with a safe default."""
    path = Path(params_path)
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            params = yaml.safe_load(f) or {}
        model_path = params.get("training", {}).get("model_output_path")
        if model_path:
            return Path(model_path)
    return Path("models/model.joblib")


_MODEL_CACHE: Any = None


def get_model() -> Any:
    """Load and cache the trained scikit-learn pipeline."""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        model_path = _resolve_model_path()
        _MODEL_CACHE = joblib.load(model_path)
    return _MODEL_CACHE


class PredictRequest(BaseModel):
    """Input schema for POST /predict with client validation rules."""

    distance_km: float
    wait_min: float = Field(..., ge=0, description="Waiting time in minutes (>= 0)")
    passengers: int
    hour: int
    luggage_bags: int
    fuel_price_rs: float = Field(..., le=150, description="Fuel price in Rs/L (<= 150)")
    booking: str
    zone: str


class PredictResponse(BaseModel):
    """Output schema for POST /predict."""

    prediction: float


app = FastAPI(title="MP258 Auto-Rickshaw Fare API", version="1.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness and readiness health check endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Predict auto-rickshaw fare in rupees and emit one JSON log line."""
    start = time.perf_counter()
    model = get_model()
    features_df = pd.DataFrame([payload.model_dump()])
    pred_value = float(model.predict(features_df)[0])
    latency_ms = round((time.perf_counter() - start) * 1000, 3)

    logger.info(
        "prediction_served",
        extra={
            "extra_data": {
                "event": "prediction",
                "prediction": round(pred_value, 4),
                "zone": payload.zone,
                "booking": payload.booking,
                "latency_ms": latency_ms,
            }
        },
    )
    return PredictResponse(prediction=pred_value)
