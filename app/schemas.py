"""Pydantic request/response schemas and input validation for SentimenID FastAPI service."""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel, Field, model_validator


def get_max_batch_size() -> int:
    return int(os.getenv("SENTIMENID_MAX_BATCH_SIZE", "32"))


def get_max_text_length() -> int:
    return int(os.getenv("SENTIMENID_MAX_TEXT_LENGTH", "1000"))


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    model_name: str = Field(..., examples=["indobenchmark/indobert-base-p1"])
    backend: str = Field(..., examples=["onnx_int8"])
    version: str = Field(..., examples=["0.1.0"])


class PredictRequest(BaseModel):
    text: str | None = Field(default=None, description="Single Indonesian review text.")
    texts: list[str] | None = Field(default=None, description="Batch list of Indonesian review texts.")

    @model_validator(mode="after")
    def validate_inputs(self) -> "PredictRequest":
        if (self.text is None and self.texts is None) or (self.text is not None and self.texts is not None):
            raise ValueError("Provide exactly one of `text` (single) or `texts` (batch).")

        items = [self.text] if self.text is not None else list(self.texts or [])
        if len(items) == 0:
            raise ValueError("`texts` must contain at least 1 non-empty string.")

        max_batch = get_max_batch_size()
        if len(items) > max_batch:
            raise ValueError(f"Batch size {len(items)} exceeds maximum allowed ({max_batch}).")

        max_chars = get_max_text_length()
        for idx, item in enumerate(items):
            if not isinstance(item, str) or item.strip() == "":
                raise ValueError(f"Item at index {idx} is empty or whitespace-only.")
            if len(item) > max_chars:
                raise ValueError(
                    f"Item at index {idx} length ({len(item)}) exceeds maximum allowed ({max_chars} chars)."
                )
        return self

    def resolved_texts(self) -> list[str]:
        return [self.text] if self.text is not None else list(self.texts or [])


class PredictionItem(BaseModel):
    text: str
    label: str
    confidence: float
    scores: dict[str, float]


class PredictResponse(BaseModel):
    backend: str
    model_name: str
    latency_ms: float
    count: int
    predictions: list[PredictionItem]
    metadata: dict[str, Any] = Field(default_factory=dict)
