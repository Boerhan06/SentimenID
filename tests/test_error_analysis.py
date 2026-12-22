"""Tests for Tahap 3: Error Analysis artifacts and category coverage."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.error_analysis import CATEGORIES

ROOT = Path(__file__).resolve().parent.parent


def test_error_analysis_artifacts_valid() -> None:
    summary_path = ROOT / "artifacts" / "error_analysis_summary.json"
    csv_path = ROOT / "artifacts" / "error_analysis_annotations.csv"
    md_path = ROOT / "reports" / "error_analysis.md"

    assert summary_path.exists()
    assert csv_path.exists()
    assert md_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    df = pd.read_csv(csv_path)

    assert summary["total_errors"] == len(df)
    assert summary["total_errors"] >= 50
    assert sum(summary["category_counts"].values()) == summary["total_errors"]
    assert set(summary["category_counts"].keys()) == set(CATEGORIES)
    assert (df["label"] != df["pred_label"]).all()
    assert df["error_category"].isin(CATEGORIES).all()
