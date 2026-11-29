"""Unit and API tests for Stage 3 (FastAPI service, validation rules, JSON logging)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as api_main


class _DummyModel:
    """Minimal deterministic stand-in for the trained sklearn pipeline."""

    def predict(self, df):
        return np.array([42.0 + 10.0 * float(df.iloc[0]["distance_km"])])


@pytest.fixture(autouse=True)
def _stub_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid loading external model artifacts during unit tests."""
    monkeypatch.setattr(api_main, "_MODEL_CACHE", _DummyModel())


def _valid_payload() -> dict:
    return {
        "distance_km": 6.5,
        "wait_min": 4.0,
        "passengers": 2,
        "hour": 14,
        "luggage_bags": 1,
        "fuel_price_rs": 96.5,
        "booking": "app",
        "zone": "Market",
    }


def test_health_endpoint() -> None:
    client = TestClient(api_main.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_valid_and_json_logging(capsys: pytest.CaptureFixture[str]) -> None:
    client = TestClient(api_main.app)
    resp = client.post("/predict", json=_valid_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body["prediction"], float)
    assert body["prediction"] == pytest.approx(107.0)

    captured = capsys.readouterr().out.strip().splitlines()
    assert len(captured) >= 1
    log_record = json.loads(captured[-1])
    assert log_record["event"] == "prediction"
    assert log_record["level"] == "INFO"
    assert log_record["prediction"] == pytest.approx(107.0)


def test_predict_rejects_fuel_price_above_150() -> None:
    client = TestClient(api_main.app)
    payload = _valid_payload()
    payload["fuel_price_rs"] = 150.1
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_rejects_negative_wait_min() -> None:
    client = TestClient(api_main.app)
    payload = _valid_payload()
    payload["wait_min"] = -0.5
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_rejects_missing_required_field() -> None:
    client = TestClient(api_main.app)
    payload = _valid_payload()
    payload.pop("zone")
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422
