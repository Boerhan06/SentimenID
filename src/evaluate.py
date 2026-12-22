"""Shared evaluation, multi-seed aggregation, and confusion matrix utilities for SentimenID."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id2label: dict[int, str],
) -> dict[str, Any]:
    """Compute Macro F1, Weighted F1, Accuracy, per-class F1, and confusion matrix."""
    labels_sorted = sorted(id2label.keys())
    target_names = [id2label[i] for i in labels_sorted]
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    cls_rep = classification_report(
        y_true,
        y_pred,
        labels=labels_sorted,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)
    per_class_f1 = {name: round(float(cls_rep[name]["f1-score"]), 4) for name in target_names}
    return {
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "accuracy": round(float(cls_rep["accuracy"]), 4),
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
        "label_order": target_names,
    }


def aggregate_seed_metrics(seed_runs: list[dict[str, Any]], ddof: int = 1) -> dict[str, Any]:
    """Aggregate multi-seed metrics with mean and sample standard deviation (ddof=1)."""
    if not seed_runs:
        raise ValueError("seed_runs must not be empty")

    macro_f1s = np.array([r["macro_f1"] for r in seed_runs], dtype=np.float64)
    accs = np.array([r["accuracy"] for r in seed_runs], dtype=np.float64)
    effective_ddof = ddof if len(seed_runs) > 1 else 0

    label_names = list(seed_runs[0]["per_class_f1"].keys())
    per_class_agg: dict[str, dict[str, float]] = {}
    for lbl in label_names:
        vals = np.array([r["per_class_f1"][lbl] for r in seed_runs], dtype=np.float64)
        per_class_agg[lbl] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=effective_ddof)), 4),
        }

    return {
        "num_seeds": len(seed_runs),
        "std_ddof": effective_ddof,
        "macro_f1_mean": round(float(np.mean(macro_f1s)), 4),
        "macro_f1_std": round(float(np.std(macro_f1s, ddof=effective_ddof)), 4),
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "accuracy_std": round(float(np.std(accs, ddof=effective_ddof)), 4),
        "per_class_f1": per_class_agg,
    }


def plot_confusion_matrix(
    cm: list[list[int]],
    labels: list[str],
    out_path: Path,
    title: str,
) -> None:
    """Save normalized + absolute count confusion matrix heatmap."""
    cm_arr = np.array(cm)
    cm_norm = cm_arr / np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)
    annot = np.empty_like(cm_arr, dtype=object)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            annot[i, j] = f"{cm_arr[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        vmin=0,
        vmax=1,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
