"""One-time final TEST evaluation script with strict anti-leakage guardrails.

Usage (ONLY AFTER all hyperparameters and model selections are locked on validation):
    .venv\\Scripts\\python.exe -m src.eval_test_once --confirm-final-test-once

Guardrails:
1. Requires explicit `--confirm-final-test-once` flag.
2. Refuses to re-run if `artifacts/metrics_test_final.json` already exists unless
   `--force-overwrite` is explicitly supplied (and logs a warning).
3. Evaluates locked baseline (`artifacts/models/baseline_tfidf_lr.joblib`) and any available
   locked transformer checkpoints (`indobert_best`, `distilbert_multi_best`) on `test`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.baseline import BaselineTextCleaner  # noqa: F401
from src.config import load_config, resolve_path
from src.data_prep import minimal_clean_transformer
from src.evaluate import compute_classification_metrics, plot_confusion_matrix


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def evaluate_hf_checkpoint_on_test(
    model_dir: Path,
    test_df: pd.DataFrame,
    id2label: dict[int, str],
    max_length: int = 128,
    batch_size: int = 32,
) -> tuple[dict[str, Any], pd.DataFrame]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
    model.eval()

    texts = test_df["text"].map(minimal_clean_transformer).tolist()
    all_logits: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits.cpu().numpy()
            all_logits.append(logits)

    logits_arr = np.concatenate(all_logits, axis=0)
    probs = _softmax(logits_arr)
    y_pred = np.argmax(logits_arr, axis=-1)
    y_true = test_df["label"].to_numpy()
    metrics = compute_classification_metrics(y_true, y_pred, id2label)

    pred_df = test_df[["text", "label", "label_name"]].copy()
    pred_df["pred_label"] = y_pred
    pred_df["pred_label_name"] = pred_df["pred_label"].map(id2label)
    pred_df["confidence"] = np.max(probs, axis=-1).round(6)
    for lbl_id, lbl_name in sorted(id2label.items()):
        pred_df[f"prob_{lbl_name}"] = probs[:, lbl_id].round(6)
    return metrics, pred_df


def run_final_test_once(
    confirm: bool,
    force_overwrite: bool = False,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    if not confirm:
        raise RuntimeError(
            "GUARDRAIL BLOCKED: Evaluating on `test` requires `--confirm-final-test-once` "
            "after all model/hyperparameter choices are locked on `validation`."
        )

    cfg = load_config(config_path)
    subset = cfg["dataset"]["subset"]
    proc_dir = resolve_path(cfg["paths"]["processed_dir"]) / subset
    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    out_path = artifacts_dir / "metrics_test_final.json"

    if out_path.exists() and not force_overwrite:
        raise RuntimeError(
            f"GUARDRAIL BLOCKED: Final test evaluation already exists at {out_path}. "
            "Do not re-run test evaluation for tuning. Pass `--force-overwrite` only if reproducing from scratch."
        )

    meta = json.loads((artifacts_dir / "dataset_metadata.json").read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in meta["id2label"].items()}
    test_df = pd.read_parquet(proc_dir / "test.parquet")

    results: dict[str, Any] = {
        "split_evaluated": "test",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_samples": len(test_df),
        "models": {},
    }

    # 1. Baseline TF-IDF + LR
    lr_path = models_dir / "baseline_tfidf_lr.joblib"
    if lr_path.exists():
        pipe = joblib.load(lr_path)
        y_pred = pipe.predict(test_df["text"].tolist())
        m = compute_classification_metrics(test_df["label"].to_numpy(), y_pred, id2label)
        results["models"]["tfidf_lr"] = m
        plot_confusion_matrix(
            m["confusion_matrix"],
            m["label_order"],
            figures_dir / "cm_baseline_test.png",
            f"TF-IDF + LR — Final Test CM (Macro F1={m['macro_f1']:.4f})",
        )

    # 2. Transformer checkpoints if present locally
    for model_key in ("distilbert_multi", "indobert"):
        ckpt_dir = models_dir / f"{model_key}_best"
        if ckpt_dir.exists() and (ckpt_dir / "config.json").exists():
            max_len = int(cfg["transformer"]["models"][model_key]["max_length"])
            m, pred_df = evaluate_hf_checkpoint_on_test(ckpt_dir, test_df, id2label, max_length=max_len)
            results["models"][model_key] = m
            pred_df.to_csv(artifacts_dir / f"predictions_test_{model_key}_best.csv", index=False)
            plot_confusion_matrix(
                m["confusion_matrix"],
                m["label_order"],
                figures_dir / f"cm_{model_key}_test.png",
                f"{model_key} — Final Test CM (Macro F1={m['macro_f1']:.4f})",
            )

    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ONE-TIME final test evaluation after locking configs.")
    parser.add_argument("--confirm-final-test-once", action="store_true", help="Explicitly unlock test split.")
    parser.add_argument("--force-overwrite", action="store_true", help="Overwrite existing metrics_test_final.json.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    res = run_final_test_once(
        confirm=args.confirm_final_test_once,
        force_overwrite=args.force_overwrite,
        config_path=args.config,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
