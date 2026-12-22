"""Multi-seed Transformer fine-tuning script for SentimenID (IndoBERT & DistilBERT Multilingual).

Strict methodological rules:
- Minimal text cleaning ONLY (preserve stopwords, negation, and morphology).
- Model selection and best checkpoint selection use ONLY `validation` Macro F1.
- `test` split is NEVER touched during training or hyperparameter selection.
- Requires >= 3 seeds (default: 42, 123, 2025) and reports mean ± sample std (ddof=1).
- Intended to run on GPU (Google Colab / Kaggle); refuses accidental full CPU training
  unless `--allow-cpu` is explicitly passed for smoke testing.
"""

from __future__ import annotations

import argparse
import inspect
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data_prep import minimal_clean_transformer
from src.evaluate import aggregate_seed_metrics, compute_classification_metrics, plot_confusion_matrix


def set_global_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def train_model_multi_seed(
    model_key: str,
    config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    seeds_override: list[int] | None = None,
    max_length_override: int | None = None,
    allow_cpu: bool = False,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError(
            "No CUDA GPU detected. Full transformer fine-tuning on local CPU is disabled by policy. "
            "Run `notebooks/train_sentimenid_gpu.ipynb` on Google Colab / Kaggle GPU, "
            "or pass `--allow-cpu` strictly for tiny smoke tests."
        )

    cfg = load_config(config_path)
    if model_key not in cfg["transformer"]["models"]:
        raise ValueError(f"Unknown model_key '{model_key}'. Options: {list(cfg['transformer']['models'])}")

    m_cfg = cfg["transformer"]["models"][model_key]
    pretrained_name = m_cfg["pretrained_name"]
    max_length = int(max_length_override or m_cfg["max_length"])
    batch_size = int(m_cfg["batch_size"])
    grad_accum = int(m_cfg.get("gradient_accumulation_steps", 1))
    learning_rate = float(m_cfg["learning_rate"])
    epochs = int(m_cfg["epochs"])
    warmup_ratio = float(m_cfg["warmup_ratio"])
    weight_decay = float(m_cfg["weight_decay"])
    seeds = seeds_override or [int(s) for s in cfg["transformer"]["seeds"]]

    subset = cfg["dataset"]["subset"]
    proc_dir = resolve_path(cfg["paths"]["processed_dir"]) / subset
    artifacts_dir = Path(output_dir) if output_dir else resolve_path(cfg["paths"]["artifacts_dir"])
    models_dir = artifacts_dir / "models"
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((resolve_path(cfg["paths"]["artifacts_dir"]) / "dataset_metadata.json").read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in meta["id2label"].items()}
    label2id = {v: k for k, v in id2label.items()}

    # Strictly train & validation only!
    train_df = pd.read_parquet(proc_dir / "train.parquet")
    val_df = pd.read_parquet(proc_dir / "validation.parquet")
    train_df["text"] = train_df["text"].map(minimal_clean_transformer)
    val_df["text"] = val_df["text"].map(minimal_clean_transformer)

    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)

    def tokenize_fn(batch: dict[str, Any]) -> dict[str, Any]:
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    train_ds = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False).map(
        tokenize_fn, batched=True, remove_columns=["text"]
    )
    val_ds = Dataset.from_pandas(val_df[["text", "label"]], preserve_index=False).map(
        tokenize_fn, batched=True, remove_columns=["text"]
    )
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported() and cfg["transformer"].get("bf16", False))
    use_fp16 = bool(torch.cuda.is_available() and not use_bf16 and cfg["transformer"].get("fp16", True))

    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        m = compute_classification_metrics(labels, preds, id2label)
        return {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"]}

    seed_results: list[dict[str, Any]] = []
    best_macro_f1 = -1.0
    best_seed: int | None = None
    best_val_probs: np.ndarray | None = None
    best_val_metrics: dict[str, Any] | None = None
    best_model_dir = models_dir / f"{model_key}_best"

    for seed in seeds:
        set_global_seed(seed)
        run_dir = artifacts_dir / "checkpoints" / f"{model_key}_seed{seed}"
        model = AutoModelForSequenceClassification.from_pretrained(
            pretrained_name,
            num_labels=len(id2label),
            id2label=id2label,
            label2id=label2id,
        )
        ta_params = inspect.signature(TrainingArguments.__init__).parameters
        ta_kwargs: dict[str, Any] = {
            "output_dir": str(run_dir),
            "eval_strategy": "epoch",
            "save_strategy": "epoch",
            "save_total_limit": 1,
            "load_best_model_at_end": True,
            "metric_for_best_model": "macro_f1",
            "greater_is_better": True,
            "learning_rate": learning_rate,
            "per_device_train_batch_size": batch_size,
            "per_device_eval_batch_size": batch_size * 2,
            "gradient_accumulation_steps": grad_accum,
            "num_train_epochs": epochs,
            "weight_decay": weight_decay,
            "fp16": use_fp16,
            "bf16": use_bf16,
            "seed": seed,
            "data_seed": seed,
            "logging_steps": 50,
            "report_to": "none",
        }
        if "warmup_ratio" in ta_params:
            ta_kwargs["warmup_ratio"] = warmup_ratio
        else:
            ta_kwargs["warmup_steps"] = warmup_ratio
        args = TrainingArguments(**ta_kwargs)
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tokenizer,
            data_collator=collator,
            compute_metrics=compute_metrics,
        )
        t0 = time.perf_counter()
        trainer.train()
        train_sec = round(time.perf_counter() - t0, 2)

        pred_out = trainer.predict(val_ds)
        logits = pred_out.predictions
        probs = softmax_np(logits)
        y_pred = np.argmax(logits, axis=-1)
        y_true = val_df["label"].to_numpy()
        val_metrics = compute_classification_metrics(y_true, y_pred, id2label)

        seed_entry = {
            "seed": seed,
            "train_seconds": train_sec,
            **val_metrics,
        }
        seed_results.append(seed_entry)

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_seed = seed
            best_val_probs = probs
            best_val_metrics = val_metrics
            if best_model_dir.exists():
                shutil.rmtree(best_model_dir)
            best_model_dir.mkdir(parents=True, exist_ok=True)
            trainer.save_model(str(best_model_dir))
            tokenizer.save_pretrained(str(best_model_dir))

        # Clean up intermediate seed checkpoints to keep disk usage tidy
        if run_dir.exists():
            shutil.rmtree(run_dir)

    assert best_val_probs is not None and best_val_metrics is not None and best_seed is not None

    # Save best-seed validation predictions CSV
    val_pred_df = val_df[["text", "label", "label_name"]].copy()
    val_pred_df["pred_label"] = np.argmax(best_val_probs, axis=-1)
    val_pred_df["pred_label_name"] = val_pred_df["pred_label"].map(id2label)
    val_pred_df["confidence"] = np.max(best_val_probs, axis=-1).round(6)
    for lbl_id, lbl_name in sorted(id2label.items()):
        val_pred_df[f"prob_{lbl_name}"] = best_val_probs[:, lbl_id].round(6)
    val_pred_df.to_csv(artifacts_dir / f"predictions_val_{model_key}_best.csv", index=False)

    # Save validation confusion matrix plot
    plot_confusion_matrix(
        cm=best_val_metrics["confusion_matrix"],
        labels=best_val_metrics["label_order"],
        out_path=figures_dir / f"cm_{model_key}_val.png",
        title=f"{model_key} (best seed={best_seed}) — Validation CM (Macro F1={best_macro_f1:.4f})",
    )

    agg = aggregate_seed_metrics(seed_results, ddof=int(cfg["project"].get("std_ddof", 1)))
    summary = {
        "model_key": model_key,
        "pretrained_name": pretrained_name,
        "split_evaluated": "validation",
        "test_split_touched": False,
        "hyperparameters": {
            "max_length": max_length,
            "batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "warmup_ratio": warmup_ratio,
            "weight_decay": weight_decay,
            "fp16": use_fp16,
            "bf16": use_bf16,
        },
        "seeds": seeds,
        "best_seed": best_seed,
        "best_model_dir": str(best_model_dir),
        "aggregate_validation": agg,
        "seed_runs": seed_results,
    }
    out_json = artifacts_dir / f"metrics_{model_key}.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed Transformer fine-tuning for SentimenID.")
    parser.add_argument("--model", required=True, choices=["indobert", "distilbert_multi"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    res = train_model_multi_seed(
        model_key=args.model,
        config_path=args.config,
        output_dir=args.output_dir,
        seeds_override=args.seeds,
        max_length_override=args.max_length,
        allow_cpu=args.allow_cpu,
    )
    agg = res["aggregate_validation"]
    print(
        f"[{args.model}] Validation Macro F1 = {agg['macro_f1_mean']:.4f} ± {agg['macro_f1_std']:.4f} "
        f"(ddof={agg['std_ddof']}, best seed={res['best_seed']})"
    )


if __name__ == "__main__":
    main()
