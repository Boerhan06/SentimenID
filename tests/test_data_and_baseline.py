"""Unit tests for Tahap 1: data preparation, duplicate audit, and TF-IDF baseline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.baseline import BaselineTextCleaner
from src.data_prep import (
    apply_dedup_policy,
    audit_duplicates,
    minimal_clean_transformer,
    normalize_for_dedup,
)

ROOT = Path(__file__).resolve().parent.parent


def test_normalize_for_dedup() -> None:
    assert normalize_for_dedup("  Enak Banget!!!  ") == "enak banget"
    assert normalize_for_dedup("Halo,  dunia.") == "halo dunia"
    assert normalize_for_dedup("") == ""


def test_minimal_clean_transformer_preserves_stopwords_and_negation() -> None:
    text = "  Makanan ini tidak enak, tapi pelayanannya sangat ramah!  "
    cleaned = minimal_clean_transformer(text)
    assert "tidak" in cleaned
    assert "yang" not in cleaned  # just verifying no spurious insertion
    assert cleaned == "Makanan ini tidak enak, tapi pelayanannya sangat ramah!"


def test_baseline_cleaner_slang_and_stopwords() -> None:
    cleaner = BaselineTextCleaner(normalize_slang=True, remove_stopwords=True)
    out = cleaner("Makanan yg gak enak bgt!! https://example.com")
    assert "tidak" in out
    assert "banget" in out
    assert "https" not in out
    assert "yg" not in out


def test_audit_and_dedup_never_modify_val_or_test() -> None:
    dfs = {
        "train": pd.DataFrame(
            {
                "text": ["bagus banget", "bagus banget", "overlap val", "jelek"],
                "label": [0, 0, 2, 2],
                "label_name": ["positive", "positive", "negative", "negative"],
                "text_norm": ["bagus banget", "bagus banget", "overlap val", "jelek"],
            }
        ),
        "validation": pd.DataFrame(
            {
                "text": ["overlap val!", "netral saja"],
                "label": [2, 1],
                "label_name": ["negative", "neutral"],
                "text_norm": ["overlap val", "netral saja"],
            }
        ),
        "test": pd.DataFrame(
            {
                "text": ["test sample"],
                "label": [0],
                "label_name": ["positive"],
                "text_norm": ["test sample"],
            }
        ),
    }
    audit = audit_duplicates(dfs)
    assert audit["intra_split"]["train"]["exact_duplicate_rows"] == 1
    assert audit["cross_split"]["train_vs_validation"]["normalized_overlap_unique_texts"] == 1
    assert audit["cross_split"]["train_vs_test"]["normalized_overlap_unique_texts"] == 0

    clean_dfs, summary = apply_dedup_policy(dfs, policy="dedup_train_and_remove_cross_val")
    assert summary["validation_modified"] is False
    assert summary["test_modified"] is False
    assert len(clean_dfs["validation"]) == 2
    assert len(clean_dfs["test"]) == 1
    assert len(clean_dfs["train"]) == 2  # dropped 1 intra dup + 1 cross-val overlap


def test_tahap1_artifacts_exist_and_no_test_leakage() -> None:
    meta_path = ROOT / "artifacts" / "dataset_metadata.json"
    dup_path = ROOT / "artifacts" / "duplicate_audit.json"
    base_path = ROOT / "artifacts" / "metrics_baseline.json"
    eda_md = ROOT / "reports" / "eda_summary.md"

    assert meta_path.exists(), "dataset_metadata.json missing"
    assert dup_path.exists(), "duplicate_audit.json missing"
    assert base_path.exists(), "metrics_baseline.json missing"
    assert eda_md.exists(), "eda_summary.md missing"

    base_metrics = json.loads(base_path.read_text(encoding="utf-8"))
    assert base_metrics["split_evaluated"] == "validation"
    assert base_metrics["test_split_touched"] is False
    assert 0.0 < base_metrics["best_tfidf_lr"]["validation_metrics"]["macro_f1"] <= 1.0
