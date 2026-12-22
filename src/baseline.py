"""TF-IDF (unigram+bigram) + Logistic Regression / Linear SVM baseline for SentimenID.

Strict anti-leakage rules:
- All preprocessing ablations and model/hyperparameter comparisons run ONLY on `validation`.
- `test` split is NEVER read or evaluated here.
- Best baseline pipeline is serialized with joblib, benchmarked on CPU (single-sentence latency
  + batch throughput), and logged to `artifacts/metrics_baseline.json`.
"""

from __future__ import annotations

import json
import os
import platform
import re
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import load_config, resolve_path

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_WS_RE = re.compile(r"\s+")

# Curated Indonesian informal slang -> formal normalization map (for baseline ablation only)
SLANG_NORM_MAP: dict[str, str] = {
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "gk": "tidak",
    "tdk": "tidak",
    "blm": "belum",
    "yg": "yang",
    "dgn": "dengan",
    "bgt": "banget",
    "bgtt": "banget",
    "aja": "saja",
    "aj": "saja",
    "klo": "kalau",
    "kalo": "kalau",
    "bs": "bisa",
    "sdh": "sudah",
    "udah": "sudah",
    "udh": "sudah",
    "tp": "tapi",
    "sm": "sama",
    "dr": "dari",
    "jd": "jadi",
    "lg": "lagi",
    "krn": "karena",
    "utk": "untuk",
    "org": "orang",
    "sy": "saya",
    "emg": "memang",
    "emang": "memang",
    "gt": "begitu",
    "gitu": "begitu",
    "kyk": "seperti",
    "kayak": "seperti",
    "pake": "pakai",
    "mantul": "mantap",
    "rekomen": "rekomendasi",
    "nyesel": "menyesal",
}

# Standard Indonesian stopwords (intentionally excluding negation words like 'tidak', 'bukan', 'kurang', 'belum')
ID_STOPWORDS_NO_NEG: set[str] = {
    "yang", "di", "ke", "dari", "dan", "atau", "pada", "untuk", "dengan", "ini", "itu",
    "di", "nya", "saya", "aku", "kami", "kita", "anda", "mereka", "dia", "ia", "tersebut",
    "adalah", "ialah", "merupakan", "sebagai", "oleh", "dalam", "akan", "telah", "sudah",
    "juga", "saja", "pun", "lah", "kah", "nya", "nya", "di", "ada", "para", "saat",
    "ketika", "karena", "sebab", "agar", "supaya", "jika", "kalau", "bila", "bahwa",
}


class BaselineTextCleaner:
    """Picklable text preprocessor for TF-IDF baseline (aggressive cleaning allowed for BoW/TF-IDF)."""

    def __init__(self, normalize_slang: bool = False, remove_stopwords: bool = False) -> None:
        self.normalize_slang = normalize_slang
        self.remove_stopwords = remove_stopwords

    def clean_one(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        s = text.lower()
        s = _URL_RE.sub(" ", s)
        s = _NON_ALNUM_RE.sub(" ", s)
        s = _WS_RE.sub(" ", s).strip()
        if not self.normalize_slang and not self.remove_stopwords:
            return s
        tokens = s.split()
        if self.normalize_slang:
            tokens = [SLANG_NORM_MAP.get(t, t) for t in tokens]
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in ID_STOPWORDS_NO_NEG]
        return " ".join(tokens)

    def __call__(self, text: str) -> str:
        return self.clean_one(text)


def build_pipeline(
    model_type: str,
    tfidf_cfg: dict[str, Any],
    normalize_slang: bool = False,
    remove_stopwords: bool = False,
    class_weight: str | None = None,
    C: float = 1.0,
    random_state: int = 42,
) -> Pipeline:
    cleaner = BaselineTextCleaner(
        normalize_slang=normalize_slang,
        remove_stopwords=remove_stopwords,
    )
    vectorizer = TfidfVectorizer(
        preprocessor=cleaner,
        ngram_range=tuple(tfidf_cfg.get("ngram_range", [1, 2])),
        max_features=tfidf_cfg.get("max_features", 50000),
        min_df=tfidf_cfg.get("min_df", 2),
        sublinear_tf=tfidf_cfg.get("sublinear_tf", True),
    )
    if model_type == "logreg":
        clf = LogisticRegression(
            C=C,
            max_iter=1000,
            class_weight=class_weight,
            random_state=random_state,
        )
    elif model_type == "linear_svm":
        clf = LinearSVC(
            C=C,
            max_iter=2000,
            class_weight=class_weight,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported baseline model_type: {model_type}")
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id2label: dict[int, str],
) -> dict[str, Any]:
    labels_sorted = sorted(id2label.keys())
    target_names = [id2label[i] for i in labels_sorted]
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    cls_rep = classification_report(
        y_true, y_pred, labels=labels_sorted, target_names=target_names, output_dict=True, zero_division=0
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


def benchmark_pipeline_cpu(
    pipeline: Pipeline,
    sample_texts: list[str],
    warmup_runs: int = 20,
    timed_runs: int = 200,
) -> dict[str, Any]:
    """Measure single-sentence latency (ms) and batch throughput (sentences/sec) on CPU."""
    # Single-sentence latency (batch size = 1)
    single_samples = [sample_texts[i % len(sample_texts)] for i in range(warmup_runs + timed_runs)]
    for t in single_samples[:warmup_runs]:
        pipeline.predict([t])

    latencies_ms: list[float] = []
    for t in single_samples[warmup_runs:]:
        t0 = time.perf_counter()
        pipeline.predict([t])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)

    # Batch throughput
    throughput: dict[str, float] = {}
    for bs in (8, 16, 32):
        batch = [sample_texts[i % len(sample_texts)] for i in range(bs)]
        for _ in range(5):
            pipeline.predict(batch)
        n_iters = 50
        t0 = time.perf_counter()
        for _ in range(n_iters):
            pipeline.predict(batch)
        elapsed = time.perf_counter() - t0
        throughput[f"batch_{bs}_sent_per_sec"] = round(float((bs * n_iters) / max(elapsed, 1e-9)), 1)

    return {
        "cpu_info": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "single_latency_ms": {
            "mean": round(float(np.mean(arr)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
        },
        "throughput": throughput,
    }


def save_confusion_matrix_plot(cm: list[list[int]], labels: list[str], out_path: Path, title: str) -> None:
    cm_arr = np.array(cm)
    cm_norm = cm_arr / np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)
    annot = np.empty_like(cm_arr, dtype=object)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            annot[i, j] = f"{cm_arr[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_baseline(config_path: str | Path | None = None) -> dict[str, Any]:
    cfg = load_config(config_path)
    subset = cfg["dataset"]["subset"]
    proc_dir = resolve_path(cfg["paths"]["processed_dir"]) / subset
    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((artifacts_dir / "dataset_metadata.json").read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in metadata["id2label"].items()}

    # Load strictly train & validation (NEVER test!)
    train_df = pd.read_parquet(proc_dir / "train.parquet")
    val_df = pd.read_parquet(proc_dir / "validation.parquet")

    X_train, y_train = train_df["text"].tolist(), train_df["label"].to_numpy()
    X_val, y_val = val_df["text"].tolist(), val_df["label"].to_numpy()

    b_cfg = cfg["baseline"]
    tfidf_cfg = b_cfg["tfidf"]
    seed = int(b_cfg.get("random_state", 42))

    # Validation ablation matrix (TF-IDF unigram+bigram + LR & Linear SVM)
    candidates = [
        {"name": "tfidf_lr_clean", "model_type": "logreg", "normalize_slang": False, "remove_stopwords": False, "class_weight": None, "C": 1.0},
        {"name": "tfidf_lr_slang", "model_type": "logreg", "normalize_slang": True, "remove_stopwords": False, "class_weight": None, "C": 1.0},
        {"name": "tfidf_lr_stopwords", "model_type": "logreg", "normalize_slang": False, "remove_stopwords": True, "class_weight": None, "C": 1.0},
        {"name": "tfidf_lr_slang_stopwords", "model_type": "logreg", "normalize_slang": True, "remove_stopwords": True, "class_weight": None, "C": 1.0},
        {"name": "tfidf_lr_balanced_C2", "model_type": "logreg", "normalize_slang": True, "remove_stopwords": False, "class_weight": "balanced", "C": 2.0},
        {"name": "tfidf_lr_C2", "model_type": "logreg", "normalize_slang": True, "remove_stopwords": False, "class_weight": None, "C": 2.0},
        {"name": "tfidf_svm_clean", "model_type": "linear_svm", "normalize_slang": False, "remove_stopwords": False, "class_weight": None, "C": 1.0},
        {"name": "tfidf_svm_slang", "model_type": "linear_svm", "normalize_slang": True, "remove_stopwords": False, "class_weight": None, "C": 1.0},
        {"name": "tfidf_svm_balanced", "model_type": "linear_svm", "normalize_slang": True, "remove_stopwords": False, "class_weight": "balanced", "C": 1.0},
    ]

    ablation_results: list[dict[str, Any]] = []
    best_lr: tuple[float, dict[str, Any], Pipeline] | None = None
    best_overall: tuple[float, dict[str, Any], Pipeline] | None = None

    for cand in candidates:
        pipe = build_pipeline(
            model_type=cand["model_type"],
            tfidf_cfg=tfidf_cfg,
            normalize_slang=cand["normalize_slang"],
            remove_stopwords=cand["remove_stopwords"],
            class_weight=cand["class_weight"],
            C=cand["C"],
            random_state=seed,
        )
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 3)

        y_pred = pipe.predict(X_val)
        metrics = evaluate_predictions(y_val, y_pred, id2label)
        entry = {
            **cand,
            "train_seconds": train_sec,
            "validation_metrics": metrics,
        }
        ablation_results.append(entry)

        score = metrics["macro_f1"]
        if cand["model_type"] == "logreg":
            if best_lr is None or score > best_lr[0]:
                best_lr = (score, entry, pipe)
        if best_overall is None or score > best_overall[0]:
            best_overall = (score, entry, pipe)

    assert best_lr is not None and best_overall is not None

    # Save best TF-IDF + LR pipeline (primary baseline required in README table)
    lr_path = models_dir / "baseline_tfidf_lr.joblib"
    joblib.dump(best_lr[2], lr_path, compress=3)
    lr_size_mb = round(lr_path.stat().st_size / (1024 * 1024), 3)

    # Also save best overall if Linear SVM beats LR
    best_overall_path = models_dir / "baseline_best_overall.joblib"
    joblib.dump(best_overall[2], best_overall_path, compress=3)
    best_overall_size_mb = round(best_overall_path.stat().st_size / (1024 * 1024), 3)

    # Benchmark best TF-IDF + LR on CPU
    lr_bench = benchmark_pipeline_cpu(
        best_lr[2],
        X_val,
        warmup_runs=int(b_cfg.get("benchmark_warmup_runs", 20)),
        timed_runs=int(b_cfg.get("benchmark_timed_runs", 200)),
    )

    # Save confusion matrix plot for best TF-IDF + LR on validation
    lr_val_metrics = best_lr[1]["validation_metrics"]
    save_confusion_matrix_plot(
        cm=lr_val_metrics["confusion_matrix"],
        labels=lr_val_metrics["label_order"],
        out_path=figures_dir / "cm_baseline_val.png",
        title=f"Baseline ({best_lr[1]['name']}) — Validation CM (Macro F1={lr_val_metrics['macro_f1']:.4f})",
    )

    output = {
        "split_evaluated": "validation",
        "test_split_touched": False,
        "train_samples": len(X_train),
        "validation_samples": len(X_val),
        "deterministic": True,
        "std_note": "N/A (deterministik)",
        "best_tfidf_lr": {
            "config": {k: v for k, v in best_lr[1].items() if k != "validation_metrics"},
            "validation_metrics": lr_val_metrics,
            "model_path": str(lr_path.relative_to(resolve_path("."))),
            "model_size_mb": lr_size_mb,
            "cpu_benchmark": lr_bench,
        },
        "best_overall_baseline": {
            "config": {k: v for k, v in best_overall[1].items() if k != "validation_metrics"},
            "validation_metrics": best_overall[1]["validation_metrics"],
            "model_path": str(best_overall_path.relative_to(resolve_path("."))),
            "model_size_mb": best_overall_size_mb,
        },
        "ablation_results": ablation_results,
    }

    out_path = artifacts_dir / "metrics_baseline.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    return output


if __name__ == "__main__":
    res = run_baseline()
    print("=== BASELINE ABLATION (VALIDATION MACRO F1) ===")
    for r in res["ablation_results"]:
        m = r["validation_metrics"]
        print(f"  {r['name']:28s} | Macro F1: {m['macro_f1']:.4f} | Acc: {m['accuracy']:.4f} | Per-class: {m['per_class_f1']}")
    lr = res["best_tfidf_lr"]
    print(f"\nBest TF-IDF + LR: {lr['config']['name']} | Val Macro F1={lr['validation_metrics']['macro_f1']:.4f} | "
          f"Size={lr['model_size_mb']} MB | CPU p50={lr['cpu_benchmark']['single_latency_ms']['p50']} ms")
