"""Tests for Tahap 2: evaluation aggregation, test-once guardrails, and GPU notebook validity."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from src.eval_test_once import run_final_test_once
from src.evaluate import aggregate_seed_metrics, compute_classification_metrics

ROOT = Path(__file__).resolve().parent.parent


def test_aggregate_seed_metrics_uses_sample_std_ddof1() -> None:
    runs = [
        {"macro_f1": 0.90, "accuracy": 0.91, "per_class_f1": {"positive": 0.94, "neutral": 0.84, "negative": 0.92}},
        {"macro_f1": 0.92, "accuracy": 0.93, "per_class_f1": {"positive": 0.95, "neutral": 0.87, "negative": 0.94}},
        {"macro_f1": 0.91, "accuracy": 0.92, "per_class_f1": {"positive": 0.94, "neutral": 0.86, "negative": 0.93}},
    ]
    agg = aggregate_seed_metrics(runs, ddof=1)
    assert agg["num_seeds"] == 3
    assert agg["std_ddof"] == 1
    assert agg["macro_f1_mean"] == 0.91
    assert agg["macro_f1_std"] == round(float(np.std([0.90, 0.92, 0.91], ddof=1)), 4)


def test_compute_classification_metrics_shape() -> None:
    id2label = {0: "positive", 1: "neutral", 2: "negative"}
    y_true = np.array([0, 1, 2, 0, 2])
    y_pred = np.array([0, 1, 2, 2, 2])
    m = compute_classification_metrics(y_true, y_pred, id2label)
    assert m["label_order"] == ["positive", "neutral", "negative"]
    assert len(m["confusion_matrix"]) == 3
    assert 0.0 < m["macro_f1"] <= 1.0


def test_eval_test_once_guardrail_blocks_without_confirm() -> None:
    with pytest.raises(RuntimeError, match="GUARDRAIL BLOCKED"):
        run_final_test_once(confirm=False)


def test_gpu_notebook_valid_json_and_python_syntax() -> None:
    nb_path = ROOT / "notebooks" / "train_sentimenid_gpu.ipynb"
    assert nb_path.exists(), "notebooks/train_sentimenid_gpu.ipynb missing"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 8
    all_code = "\n".join("".join(c["source"]) for c in code_cells)
    for c in code_cells:
        ast.parse("".join(c["source"]))
    assert "indobenchmark/indobert-base-p1" in all_code
    assert "distilbert-base-multilingual-cased" in all_code
    assert "RUN_FINAL_TEST_ONCE = False" in all_code
    assert "[42, 123, 2025]" in all_code
