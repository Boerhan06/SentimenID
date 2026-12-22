"""FastAPI unit & contract tests using a lightweight deterministic mock predictor (CI-fast)."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import app


class FakeSentimentPredictor:
    """Lightweight deterministic mock predictor so API tests run in milliseconds without large weights."""

    backend = "mock_onnx_int8"
    model_name = "indobenchmark/indobert-base-p1-mock"

    def predict(self, texts: list[str], batch_size: int = 32) -> list[dict[str, Any]]:
        out = []
        for t in texts:
            tl = t.lower()
            if any(w in tl for w in ("enak", "bagus", "mantap", "ramah", "😊")):
                scores = {"positive": 0.92, "neutral": 0.05, "negative": 0.03}
                label = "positive"
            elif any(w in tl for w in ("buruk", "kecewa", "mahal", "jelek", "😡")):
                scores = {"positive": 0.04, "neutral": 0.06, "negative": 0.90}
                label = "negative"
            else:
                scores = {"positive": 0.10, "neutral": 0.80, "negative": 0.10}
                label = "neutral"
            out.append({"label": label, "confidence": scores[label], "scores": scores})
        return out


@pytest.fixture()
def client() -> TestClient:
    app.state.predictor = FakeSentimentPredictor()
    with TestClient(app) as c:
        yield c
    app.state.predictor = None


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["backend"] == "mock_onnx_int8"
    assert body["model_name"] == "indobenchmark/indobert-base-p1-mock"
    assert "version" in body


def test_predict_single_text(client: TestClient) -> None:
    resp = client.post("/predict", json={"text": "Makanannya enak dan pelayanannya ramah 😊"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 1
    assert body["backend"] == "mock_onnx_int8"
    assert body["latency_ms"] >= 0.0
    assert body["predictions"][0]["label"] == "positive"
    assert sum(body["predictions"][0]["scores"].values()) == pytest.approx(1.0, abs=1e-4)


def test_predict_batch_preserves_order(client: TestClient) -> None:
    texts = [
        "Kecewa berat, sangat buruk 😡",
        "Toko buka pukul 09.00 WIB",
        "Mantap sekali, sangat bagus!",
    ]
    resp = client.post("/predict", json={"texts": texts})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 3
    assert [p["text"] for p in body["predictions"]] == texts
    assert [p["label"] for p in body["predictions"]] == ["negative", "neutral", "positive"]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"text": ""},
        {"text": "    "},
        {"texts": []},
        {"texts": ["bagus", "   "]},
        {"text": "a", "texts": ["b"]},
        {"texts": ["kalimat valid"] * 33},  # exceeds default max batch size 32
        {"text": "x" * 1001},  # exceeds default max text length 1000
    ],
)
def test_predict_rejects_invalid_inputs(client: TestClient, payload: dict[str, Any]) -> None:
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422
