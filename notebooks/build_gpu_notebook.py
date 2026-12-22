"""Generator for self-contained Google Colab / Kaggle GPU notebook (`notebooks/train_sentimenid_gpu.ipynb`)."""

from __future__ import annotations

import ast
import json
from pathlib import Path


def md_cell(text: str, cell_id: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


def code_cell(code: str, cell_id: str) -> dict:
    src = code.strip("\n")
    ast.parse(src)  # Fail fast if any cell has invalid Python syntax
    return {
        "cell_type": "code",
        "id": cell_id,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.split("\n")],
    }


def build_notebook(out_path: Path) -> None:
    cells = [
        md_cell(
            """# SentimenID — Multi-Seed Transformer Fine-Tuning (Google Colab / Kaggle GPU)

Notebook self-contained untuk **Tahap 2 — Fine-Tuning Transformer** pada dataset **IndoNLU SmSA** (`indonlp/indonlu`, subset `smsa`, `refs/convert/parquet`).

### Model yang Dilatih (3 Seed: `42`, `123`, `2025`)
1. **Model Utama:** `indobenchmark/indobert-base-p1`
2. **Model Pembanding Ringan:** `distilbert-base-multilingual-cased`

### Aturan Anti-Leakage & Reproducibility
- Deduplikasi (`dedup_train_and_remove_cross_val`) identik dengan pipeline lokal (`train=10.916`, `validation=1.260`, `test=500`).
- Preprocessing transformer **minimal** (strip whitespace berlebih saja; **tanpa** stopword removal dan **tanpa** stemming).
- `max_length=128` (terverifikasi dari EDA Tahap 1: `<0.2%` sampel terpotong pada kedua tokenizer).
- Seleksi best checkpoint per seed dilakukan **hanya** berdasarkan `validation macro_f1`.
- Evaluasi `test` berada di sel terpisah paling bawah dengan guardrail `RUN_FINAL_TEST_ONCE = False` secara default — ubah ke `True` **hanya satu kali** setelah konfigurasi terkunci.

### Artifak yang Diekspor ke `sentimenid_gpu_artifacts.zip`
- `metrics_indobert.json` & `metrics_distilbert_multi.json` (per-seed + `mean ± std`, `ddof=1`)
- `predictions_val_indobert_best.csv` & `predictions_val_distilbert_multi_best.csv`
- `figures/cm_indobert_val.png` & `figures/cm_distilbert_multi_val.png`
- `models/indobert_best/` & `models/distilbert_multi_best/` (weights & tokenizer seed terbaik)
- (Saat `RUN_FINAL_TEST_ONCE = True`) `metrics_test_transformers.json`, `predictions_test_indobert_best.csv`, `figures/cm_indobert_test.png`, `figures/cm_distilbert_multi_test.png`""",
            "cell-intro",
        ),
        code_cell(
            """# 1. Deteksi Lingkungan (Colab / Kaggle), GPU Check & Output Directory
import os
import sys
from pathlib import Path
import torch

IN_COLAB = "google.colab" in sys.modules or "COLAB_GPU" in os.environ
IN_KAGGLE = Path("/kaggle/working").exists()

USE_GOOGLE_DRIVE = True  # Ubah ke False jika di Colab tidak ingin mount Drive

if IN_COLAB and USE_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUTPUT_DIR = Path("/content/drive/MyDrive/SentimenID_artifacts")
elif IN_KAGGLE:
    OUTPUT_DIR = Path("/kaggle/working/sentimenid_artifacts")
else:
    OUTPUT_DIR = Path("./sentimenid_artifacts")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "models").mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "figures").mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available(), "GPU CUDA tidak terdeteksi! Aktifkan GPU di Runtime / Accelerator settings."
GPU_NAME = torch.cuda.get_device_name(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
SUPPORTS_BF16 = bool(torch.cuda.is_bf16_supported())
env_name = "Colab" if IN_COLAB else ("Kaggle" if IN_KAGGLE else "Local")
print(f"Environment : {env_name}")
print(f"GPU         : {GPU_NAME} ({VRAM_GB:.1f} GB VRAM) | bf16={SUPPORTS_BF16}")
print(f"OUTPUT_DIR  : {OUTPUT_DIR}")""",
            "cell-env",
        ),
        code_cell(
            """# 2. Instalasi Dependensi (Pin Versi Kompatibel)
import subprocess, sys

PKGS = [
    "datasets>=3.0.0",
    "huggingface-hub>=0.25.0",
    "transformers>=4.45.0",
    "accelerate>=1.0.0",
    "scikit-learn>=1.5.0",
    "pandas>=2.2.0",
    "matplotlib>=3.9.0",
    "seaborn>=0.13.0",
    "pyarrow>=17.0.0",
    "safetensors>=0.4.5",
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PKGS])

import datasets, transformers, sklearn
print(
    f"torch={torch.__version__} | transformers={transformers.__version__} | "
    f"datasets={datasets.__version__} | sklearn={sklearn.__version__}"
)""",
            "cell-install",
        ),
        code_cell(
            """# 3. Konfigurasi Eksperimen (Tersinkronisasi dengan configs/experiment.yaml)
CONFIG = {
    "dataset_repo": "indonlp/indonlu",
    "dataset_subset": "smsa",
    "dataset_revision": "refs/convert/parquet",
    "seeds": [42, 123, 2025],
    "std_ddof": 1,
    "models": {
        "indobert": {
            "pretrained_name": "indobenchmark/indobert-base-p1",
            "max_length": 128,
            "batch_size": 16,
            "gradient_accumulation_steps": 1,
            "learning_rate": 2e-5,
            "epochs": 4,
            "warmup_ratio": 0.10,
            "weight_decay": 0.01,
        },
        "distilbert_multi": {
            "pretrained_name": "distilbert-base-multilingual-cased",
            "max_length": 128,
            "batch_size": 16,
            "gradient_accumulation_steps": 1,
            "learning_rate": 3e-5,
            "epochs": 4,
            "warmup_ratio": 0.10,
            "weight_decay": 0.01,
        },
    },
}

# GUARDRAIL: Biarkan False selama eksperimen/validasi.
# Ubah ke True HANYA SEKALI di akhir setelah seluruh konfigurasi terkunci.
RUN_FINAL_TEST_ONCE = False""",
            "cell-config",
        ),
        code_cell(
            """# 4. Muat Dataset IndoNLU SmSA (Parquet) & Terapkan Hygiene Deduplikasi Identik Lokal
import re
import pandas as pd
from datasets import load_dataset

_PUNCT_RE = re.compile(r"[^\\w\\s]", flags=re.UNICODE)
_WS_RE = re.compile(r"\\s+")

def normalize_for_dedup(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = _PUNCT_RE.sub(" ", text.lower().strip())
    return _WS_RE.sub(" ", s).strip()

def minimal_clean_transformer(text: str) -> str:
    \"\"\"Pembersihan minimal: JANGAN hapus stopword dan JANGAN stemming.\"\"\"
    if not isinstance(text, str):
        return ""
    return _WS_RE.sub(" ", text).strip()

repo = CONFIG["dataset_repo"]
sub = CONFIG["dataset_subset"]
rev = CONFIG["dataset_revision"]
data_files = {
    split: f"hf://datasets/{repo}@{rev}/{sub}/{split}/*.parquet"
    for split in ("train", "validation", "test")
}
raw_ds = load_dataset("parquet", data_files=data_files)

label_feature = raw_ds["train"].features.get("label")
id2label = (
    {i: name for i, name in enumerate(label_feature.names)}
    if hasattr(label_feature, "names") and label_feature.names
    else {0: "positive", 1: "neutral", 2: "negative"}
)
label2id = {v: k for k, v in id2label.items()}

dfs = {}
for split in ("train", "validation", "test"):
    df = raw_ds[split].to_pandas()
    df["text"] = df["text"].fillna("").astype(str).map(minimal_clean_transformer)
    df["label"] = df["label"].astype(int)
    df["label_name"] = df["label"].map(id2label)
    df["text_norm"] = df["text"].map(normalize_for_dedup)
    dfs[split] = df

# Deduplikasi train saja (dedup_train_and_remove_cross_val); validation & test utuh!
df_tr = dfs["train"]
conflict_texts = set(df_tr.groupby("text")["label"].nunique().loc[lambda s: s > 1].index)
df_tr = df_tr[~df_tr["text"].isin(conflict_texts)].drop_duplicates(subset=["text"], keep="first")
val_norms = set(dfs["validation"]["text_norm"])
df_tr = df_tr[~df_tr["text_norm"].isin(val_norms)].reset_index(drop=True)
dfs["train"] = df_tr

print("id2label:", id2label)
print("Split sizes:", {k: len(v) for k, v in dfs.items()})
assert len(dfs["train"]) == 10916 and len(dfs["validation"]) == 1260 and len(dfs["test"]) == 500""",
            "cell-data",
        ),
        code_cell(
            """# 5. Utilitas Evaluasi, Seeding, Plotting & Fungsi Training Multi-Seed
import inspect
import json
import random
import shutil
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import Dataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)

def compute_metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels_sorted = sorted(id2label.keys())
    names = [id2label[i] for i in labels_sorted]
    rep = classification_report(
        y_true, y_pred, labels=labels_sorted, target_names=names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "accuracy": round(float(rep["accuracy"]), 4),
        "per_class_f1": {n: round(float(rep[n]["f1-score"]), 4) for n in names},
        "confusion_matrix": cm.tolist(),
        "label_order": names,
    }

def aggregate_runs(runs: list, ddof: int = 1) -> dict:
    eff_ddof = ddof if len(runs) > 1 else 0
    f1s = np.array([r["macro_f1"] for r in runs], dtype=np.float64)
    accs = np.array([r["accuracy"] for r in runs], dtype=np.float64)
    lbls = list(runs[0]["per_class_f1"].keys())
    per_cls = {}
    for l in lbls:
        v = np.array([r["per_class_f1"][l] for r in runs], dtype=np.float64)
        per_cls[l] = {
            "mean": round(float(np.mean(v)), 4),
            "std": round(float(np.std(v, ddof=eff_ddof)), 4),
        }
    return {
        "num_seeds": len(runs),
        "std_ddof": eff_ddof,
        "macro_f1_mean": round(float(np.mean(f1s)), 4),
        "macro_f1_std": round(float(np.std(f1s, ddof=eff_ddof)), 4),
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "accuracy_std": round(float(np.std(accs, ddof=eff_ddof)), 4),
        "per_class_f1": per_cls,
    }

def save_cm(cm: list, labels: list, out_path: Path, title: str) -> None:
    arr = np.array(cm)
    norm = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1)
    annot = np.empty_like(arr, dtype=object)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            annot[i, j] = f"{arr[i, j]}\\n({norm[i, j]*100:.1f}%)"
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(norm, annot=annot, fmt="", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def run_multi_seed_training(model_key: str) -> dict:
    m_cfg = CONFIG["models"][model_key]
    pretrained = m_cfg["pretrained_name"]
    max_len = m_cfg["max_length"]
    tokenizer = AutoTokenizer.from_pretrained(pretrained)

    def tok_fn(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_len)

    train_ds = Dataset.from_pandas(dfs["train"][["text", "label"]], preserve_index=False).map(
        tok_fn, batched=True, remove_columns=["text"]
    )
    val_ds = Dataset.from_pandas(dfs["validation"][["text", "label"]], preserve_index=False).map(
        tok_fn, batched=True, remove_columns=["text"]
    )
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_arg_name = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
    tr_params = inspect.signature(Trainer.__init__).parameters
    tok_arg_name = "processing_class" if "processing_class" in tr_params else "tokenizer"

    def hf_compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        m = compute_metrics_dict(labels, preds)
        return {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"]}

    seed_runs = []
    best_f1 = -1.0
    best_seed = None
    best_probs = None
    best_metrics = None
    best_dir = OUTPUT_DIR / "models" / f"{model_key}_best"

    for seed in CONFIG["seeds"]:
        print(f"\\n=== Training {model_key} ({pretrained}) | seed={seed} ===")
        set_global_seed(seed)
        seed_save_dir = OUTPUT_DIR / "models" / f"{model_key}_seed{seed}"
        ckpt_tmp = Path(f"/tmp/sentimenid_{model_key}_seed{seed}")
        if ckpt_tmp.exists():
            shutil.rmtree(ckpt_tmp)

        model = AutoModelForSequenceClassification.from_pretrained(
            pretrained, num_labels=len(id2label), id2label=id2label, label2id=label2id
        )
        ta_kwargs = {
            "output_dir": str(ckpt_tmp),
            eval_arg_name: "epoch",
            "save_strategy": "epoch",
            "save_total_limit": 1,
            "load_best_model_at_end": True,
            "metric_for_best_model": "macro_f1",
            "greater_is_better": True,
            "learning_rate": m_cfg["learning_rate"],
            "per_device_train_batch_size": m_cfg["batch_size"],
            "per_device_eval_batch_size": m_cfg["batch_size"] * 2,
            "gradient_accumulation_steps": m_cfg["gradient_accumulation_steps"],
            "num_train_epochs": m_cfg["epochs"],
            "weight_decay": m_cfg["weight_decay"],
            "fp16": not SUPPORTS_BF16,
            "bf16": SUPPORTS_BF16,
            "seed": seed,
            "data_seed": seed,
            "logging_steps": 100,
            "report_to": "none",
        }
        if "warmup_ratio" in ta_params:
            ta_kwargs["warmup_ratio"] = m_cfg["warmup_ratio"]
        else:
            ta_kwargs["warmup_steps"] = m_cfg["warmup_ratio"]
        trainer_kwargs = {
            "model": model,
            "args": TrainingArguments(**ta_kwargs),
            "train_dataset": train_ds,
            "eval_dataset": val_ds,
            tok_arg_name: tokenizer,
            "data_collator": collator,
            "compute_metrics": hf_compute_metrics,
        }
        trainer = Trainer(**trainer_kwargs)
        t0 = time.perf_counter()
        trainer.train()
        elapsed = round(time.perf_counter() - t0, 2)

        pred_out = trainer.predict(val_ds)
        logits = pred_out.predictions
        probs = softmax_np(logits)
        y_pred = np.argmax(logits, axis=-1)
        val_m = compute_metrics_dict(dfs["validation"]["label"].to_numpy(), y_pred)
        print(f"Seed {seed} | Val Macro F1={val_m['macro_f1']:.4f} | Acc={val_m['accuracy']:.4f} | Time={elapsed}s")

        # Simpan checkpoint terbaik tiap seed untuk evaluasi test 3-seed sekali jalan di akhir
        if seed_save_dir.exists():
            shutil.rmtree(seed_save_dir)
        seed_save_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(seed_save_dir))
        tokenizer.save_pretrained(str(seed_save_dir))

        seed_runs.append({"seed": seed, "train_seconds": elapsed, **val_m})
        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            best_seed = seed
            best_probs = probs
            best_metrics = val_m
            if best_dir.exists():
                shutil.rmtree(best_dir)
            shutil.copytree(seed_save_dir, best_dir)

        shutil.rmtree(ckpt_tmp, ignore_errors=True)
        del trainer, model
        torch.cuda.empty_cache()

    val_pred_df = dfs["validation"][["text", "label", "label_name"]].copy()
    val_pred_df["pred_label"] = np.argmax(best_probs, axis=-1)
    val_pred_df["pred_label_name"] = val_pred_df["pred_label"].map(id2label)
    val_pred_df["confidence"] = np.max(best_probs, axis=-1).round(6)
    for lid, lname in sorted(id2label.items()):
        val_pred_df[f"prob_{lname}"] = best_probs[:, lid].round(6)
    val_pred_df.to_csv(OUTPUT_DIR / f"predictions_val_{model_key}_best.csv", index=False)

    save_cm(
        best_metrics["confusion_matrix"],
        best_metrics["label_order"],
        OUTPUT_DIR / "figures" / f"cm_{model_key}_val.png",
        f"{model_key} (best seed={best_seed}) — Validation CM (Macro F1={best_f1:.4f})",
    )

    agg = aggregate_runs(seed_runs, ddof=CONFIG["std_ddof"])
    summary = {
        "model_key": model_key,
        "pretrained_name": pretrained,
        "split_evaluated": "validation",
        "test_split_touched": False,
        "gpu_name": GPU_NAME,
        "hyperparameters": m_cfg,
        "seeds": CONFIG["seeds"],
        "best_seed": best_seed,
        "aggregate_validation": agg,
        "seed_runs": seed_runs,
    }
    (OUTPUT_DIR / f"metrics_{model_key}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\\n>>> [{model_key}] Val Macro F1 = {agg['macro_f1_mean']:.4f} ± {agg['macro_f1_std']:.4f} (best seed={best_seed})")
    return summary""",
            "cell-trainer",
        ),
        code_cell(
            """# 6. Jalankan Fine-Tuning IndoBERT (3 Seed)
indobert_summary = run_multi_seed_training("indobert")""",
            "cell-train-indobert",
        ),
        code_cell(
            """# 7. Jalankan Fine-Tuning DistilBERT Multibahasa (3 Seed)
distilbert_summary = run_multi_seed_training("distilbert_multi")""",
            "cell-train-distilbert",
        ),
        code_cell(
            """# 8. Ringkasan Perbandingan Validation (3 Seed)
rows = []
for key, res in [("IndoBERT", indobert_summary), ("DistilBERT Multibahasa", distilbert_summary)]:
    agg = res["aggregate_validation"]
    rows.append({
        "Model": key,
        "Val Macro F1 (mean)": agg["macro_f1_mean"],
        "Std (ddof=1)": agg["macro_f1_std"],
        "Val Accuracy (mean)": agg["accuracy_mean"],
        "Best Seed": res["best_seed"],
    })
pd.DataFrame(rows)""",
            "cell-val-summary",
        ),
        md_cell(
            """---
## 9. Evaluasi Final pada Split `test` (SATU KALI SAJA Setelah Konfigurasi Terkunci)

> **PERINGATAN ANTI-LEAKAGE:** Hanya ubah `RUN_FINAL_TEST_ONCE = True` di Sel 3 setelah kamu puas dengan hasil validasi di atas dan tidak akan mengubah hyperparameter lagi. Sel ini mengevaluasi ketiga seed per model pada `test` untuk mendapatkan `mean ± std (ddof=1)` yang jujur, serta mengekspor `predictions_test_indobert_best.csv` untuk Tahap 3 Error Analysis.""",
            "cell-test-header",
        ),
        code_cell(
            """# 9. Evaluasi Test Satu Kali (Gated)
if not RUN_FINAL_TEST_ONCE:
    print("Test evaluation SKIPPED (RUN_FINAL_TEST_ONCE=False). Review validation metrics first, then set True once to lock final test scores.")
else:
    test_results = {
        "split_evaluated": "test",
        "test_samples": len(dfs["test"]),
        "models": {},
    }
    for model_key, val_summary in [("indobert", indobert_summary), ("distilbert_multi", distilbert_summary)]:
        max_len = CONFIG["models"][model_key]["max_length"]
        best_val_seed = val_summary["best_seed"]
        seed_test_runs = []

        for seed in CONFIG["seeds"]:
            ckpt_dir = OUTPUT_DIR / "models" / f"{model_key}_seed{seed}"
            tok = AutoTokenizer.from_pretrained(str(ckpt_dir))
            mdl = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir)).to("cuda")
            mdl.eval()

            texts = dfs["test"]["text"].tolist()
            all_logits = []
            with torch.no_grad():
                for i in range(0, len(texts), 32):
                    enc = tok(
                        texts[i : i + 32], truncation=True, padding=True, max_length=max_len, return_tensors="pt"
                    ).to("cuda")
                    all_logits.append(mdl(**enc).logits.cpu().numpy())
            logits_arr = np.concatenate(all_logits, axis=0)
            probs = softmax_np(logits_arr)
            y_pred = np.argmax(logits_arr, axis=-1)
            tm = compute_metrics_dict(dfs["test"]["label"].to_numpy(), y_pred)
            seed_test_runs.append({"seed": seed, **tm})

            if seed == best_val_seed:
                pred_df = dfs["test"][["text", "label", "label_name"]].copy()
                pred_df["pred_label"] = y_pred
                pred_df["pred_label_name"] = pred_df["pred_label"].map(id2label)
                pred_df["confidence"] = np.max(probs, axis=-1).round(6)
                for lid, lname in sorted(id2label.items()):
                    pred_df[f"prob_{lname}"] = probs[:, lid].round(6)
                pred_df.to_csv(OUTPUT_DIR / f"predictions_test_{model_key}_best.csv", index=False)
                save_cm(
                    tm["confusion_matrix"],
                    tm["label_order"],
                    OUTPUT_DIR / "figures" / f"cm_{model_key}_test.png",
                    f"{model_key} (best val seed={best_val_seed}) — Final Test CM (Macro F1={tm['macro_f1']:.4f})",
                )
            del mdl
            torch.cuda.empty_cache()

        agg_t = aggregate_runs(seed_test_runs, ddof=CONFIG["std_ddof"])
        test_results["models"][model_key] = {
            "best_val_seed": best_val_seed,
            "aggregate_test": agg_t,
            "seed_runs": seed_test_runs,
        }
        print(f"[FINAL TEST] {model_key}: Macro F1 = {agg_t['macro_f1_mean']:.4f} ± {agg_t['macro_f1_std']:.4f}")

    (OUTPUT_DIR / "metrics_test_transformers.json").write_text(
        json.dumps(test_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Saved metrics_test_transformers.json")""",
            "cell-test-eval",
        ),
        code_cell(
            """# 10. Bersihkan Checkpoint Seed Non-Best & Kemas Artifak ke ZIP untuk Diunduh ke Repo Lokal
import zipfile

# Hapus folder *_seed* agar file ZIP ringkas (hanya menyimpan *_best)
for model_key in ("indobert", "distilbert_multi"):
    for seed in CONFIG["seeds"]:
        d = OUTPUT_DIR / "models" / f"{model_key}_seed{seed}"
        if d.exists():
            shutil.rmtree(d)

zip_path = OUTPUT_DIR.parent / "sentimenid_gpu_artifacts.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in OUTPUT_DIR.rglob("*"):
        if p.is_file():
            zf.write(p, arcname=p.relative_to(OUTPUT_DIR))

size_mb = zip_path.stat().st_size / (1024 * 1024)
print(f"Berhasil dikemas: {zip_path} ({size_mb:.1f} MB)")
print("Ekstrak isi ZIP ini ke folder `artifacts/` lokal (dan pindahkan `figures/*.png` ke `reports/figures/`).")

if IN_COLAB:
    from google.colab import files
    # Uncomment baris berikut jika ingin langsung memicu download browser dari Colab:
    # files.download(str(zip_path))""",
            "cell-zip",
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {out_path} ({len(cells)} cells, all code cells AST-validated)")


if __name__ == "__main__":
    build_notebook(Path("notebooks/train_sentimenid_gpu.ipynb"))
