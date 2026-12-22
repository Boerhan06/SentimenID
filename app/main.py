"""FastAPI production serving app for SentimenID.

Endpoints:
- GET  /health  -> service status, model name, active backend (`onnx_int8`/`onnx_fp32`/`int8`/`fp32`/`baseline`), version
- POST /predict -> single or batch sentiment classification with latency reporting
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request

from app.schemas import HealthResponse, PredictionItem, PredictRequest, PredictResponse
from src import __version__
from src.inference import SentimentPredictor


def build_default_predictor() -> SentimentPredictor:
    backend = os.getenv("SENTIMENID_MODEL_BACKEND", "onnx_int8").lower()
    model_dir = Path(os.getenv("SENTIMENID_MODEL_DIR", "artifacts/models/indobert_best"))
    onnx_path = Path(os.getenv("SENTIMENID_ONNX_PATH", "artifacts/onnx/indobert_int8.onnx"))
    baseline_path = Path(os.getenv("SENTIMENID_BASELINE_PATH", "artifacts/models/baseline_tfidf_lr.joblib"))

    # Graceful fallback if configured transformer/ONNX weights are absent (e.g. minimal CI)
    if backend in ("onnx", "onnx_int8", "onnx_fp32") and not onnx_path.exists():
        if model_dir.exists():
            backend = "int8"
        elif baseline_path.exists():
            backend = "baseline"
    elif backend in ("fp32", "int8") and not model_dir.exists() and baseline_path.exists():
        backend = "baseline"

    return SentimentPredictor(
        backend=backend,
        model_dir=model_dir,
        onnx_path=onnx_path if onnx_path.exists() else None,
        baseline_path=baseline_path,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not hasattr(app.state, "predictor") or app.state.predictor is None:
        app.state.predictor = build_default_predictor()
    yield


app = FastAPI(
    title="SentimenID API",
    description="Indonesian Sentiment Classification API powered by IndoBERT (ONNX Runtime / INT8 / FP32).",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    predictor: SentimentPredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model predictor is not initialized.")
    return HealthResponse(
        status="ok",
        model_name=predictor.model_name,
        backend=predictor.backend,
        version=__version__,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    predictor: SentimentPredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model predictor is not initialized.")

    texts = payload.resolved_texts()
    t0 = time.perf_counter()
    raw_preds = predictor.predict(texts)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    items = [
        PredictionItem(
            text=txt,
            label=p["label"],
            confidence=p["confidence"],
            scores=p["scores"],
        )
        for txt, p in zip(texts, raw_preds)
    ]
    return PredictResponse(
        backend=predictor.backend,
        model_name=predictor.model_name,
        latency_ms=latency_ms,
        count=len(items),
        predictions=items,
    )
