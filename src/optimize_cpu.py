"""CPU Optimization & Fair Benchmarking for SentimenID (Tahap 4).

Compares 4 CPU inference variants of the best IndoBERT model (`indobert_best`):
1. PyTorch FP32 (reference)
2. PyTorch Dynamic Quantization INT8 (`quantize_dynamic` on `nn.Linear`)
3. ONNX Runtime FP32 (exported from PyTorch + logit parity check)
4. ONNX Runtime Dynamic INT8 (`onnxruntime.quantization.quantize_dynamic`)

Measures fairly on CPU:
- Logit & argmax parity between PyTorch FP32 and ONNX FP32
- Validation Macro F1 (full n=1,260) and exact absolute/relative delta vs FP32
- Single-sentence latency (batch=1: mean, p50, p95 ms after warmup)
- Batch throughput (sentences/sec for batch=8, 16, 32)
- Total model size on disk (MB)

Saves results to `artifacts/benchmark_cpu.json`.
"""

from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic as ort_quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import load_config, resolve_path
from src.data_prep import minimal_clean_transformer
from src.evaluate import compute_classification_metrics
from src.inference import SentimentPredictor, detect_torch_quant_engine, softmax_np


def dir_size_mb(path: Path) -> float:
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 2)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def export_indobert_to_onnx(
    model_dir: Path,
    onnx_fp32_path: Path,
    onnx_int8_path: Path,
    max_length: int = 128,
) -> dict[str, Any]:
    """Export IndoBERT PyTorch FP32 model to ONNX FP32 and ONNX Dynamic INT8."""
    onnx_fp32_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()

    dummy = tokenizer(
        "makanan di restoran ini sangat enak dan pelayanannya ramah",
        return_tensors="pt",
        max_length=max_length,
        padding="max_length",
        truncation=True,
    )
    input_names = ["input_ids", "attention_mask"]
    inputs_tuple: tuple[torch.Tensor, ...] = (dummy["input_ids"], dummy["attention_mask"])
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size"},
    }
    if "token_type_ids" in dummy:
        input_names.append("token_type_ids")
        inputs_tuple = (*inputs_tuple, dummy["token_type_ids"])
        dynamic_axes["token_type_ids"] = {0: "batch_size", 1: "sequence_length"}

    export_kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": ["logits"],
        "dynamic_axes": dynamic_axes,
        "opset_version": 14,
        "do_constant_folding": True,
    }
    # Use legacy TorchScript ONNX exporter on PyTorch 2.x for clean single-file dynamic-axes export
    import inspect
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(model, inputs_tuple, str(onnx_fp32_path), **export_kwargs)

    # Dynamic INT8 quantization on ONNX (MatMul / Gemm weights -> QInt8)
    ort_quantize_dynamic(
        model_input=str(onnx_fp32_path),
        model_output=str(onnx_int8_path),
        weight_type=QuantType.QInt8,
    )

    return {
        "onnx_fp32_path": str(onnx_fp32_path),
        "onnx_fp32_size_mb": dir_size_mb(onnx_fp32_path),
        "onnx_int8_path": str(onnx_int8_path),
        "onnx_int8_size_mb": dir_size_mb(onnx_int8_path),
    }


def save_pytorch_int8_artifact(model_dir: Path, int8_pt_path: Path) -> tuple[str, float]:
    """Apply PyTorch dynamic INT8 quantization on Linear layers and save to measure disk size."""
    engine = detect_torch_quant_engine()
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()
    quant_fn = getattr(torch.ao.quantization, "quantize_dynamic", None) or torch.quantization.quantize_dynamic
    qmodel = quant_fn(model, {torch.nn.Linear}, dtype=torch.qint8)
    int8_pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(qmodel.state_dict(), int8_pt_path)
    return engine, dir_size_mb(int8_pt_path)


def verify_fp32_onnx_parity(
    pt_predictor: SentimentPredictor,
    onnx_predictor: SentimentPredictor,
    sample_texts: list[str],
) -> dict[str, Any]:
    """Verify numerical parity between PyTorch FP32 and ONNX Runtime FP32."""
    pt_logits = pt_predictor.predict_logits(sample_texts)
    ort_logits = onnx_predictor.predict_logits(sample_texts)
    pt_probs = softmax_np(pt_logits)
    ort_probs = softmax_np(ort_logits)

    max_logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    mean_logit_diff = float(np.mean(np.abs(pt_logits - ort_logits)))
    max_prob_diff = float(np.max(np.abs(pt_probs - ort_probs)))
    argmax_match = float(np.mean(np.argmax(pt_logits, axis=-1) == np.argmax(ort_logits, axis=-1)))

    return {
        "num_samples_checked": len(sample_texts),
        "max_abs_logit_diff": round(max_logit_diff, 6),
        "mean_abs_logit_diff": round(mean_logit_diff, 6),
        "max_abs_prob_diff": round(max_prob_diff, 6),
        "argmax_agreement_pct": round(100.0 * argmax_match, 3),
        "parity_passed": bool(max_logit_diff < 1e-3 and argmax_match == 1.0),
    }


def benchmark_predictor_cpu(
    predictor: SentimentPredictor,
    val_texts: list[str],
    val_labels: np.ndarray,
    id2label: dict[int, str],
    warmup_runs: int = 10,
    single_timed_runs: int = 60,
    batch_iters: int = 6,
) -> dict[str, Any]:
    """Run full validation accuracy/Macro F1 + fair CPU latency & throughput benchmark."""
    # 1. Full validation Macro F1
    preds_list = predictor.predict(val_texts, batch_size=32)
    label2id = {v: k for k, v in id2label.items()}
    y_pred = np.array([label2id[p["label"]] for p in preds_list], dtype=np.int64)
    val_metrics = compute_classification_metrics(val_labels, y_pred, id2label)

    # 2. Single-sentence latency (batch=1) with warmup
    single_samples = [val_texts[i % len(val_texts)] for i in range(warmup_runs + single_timed_runs)]
    for t in single_samples[:warmup_runs]:
        predictor.predict_logits([t])

    lat_ms: list[float] = []
    for t in single_samples[warmup_runs:]:
        t0 = time.perf_counter()
        predictor.predict_logits([t])
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    lat_arr = np.array(lat_ms, dtype=np.float64)

    # 3. Batch throughput (batch = 8, 16, 32)
    throughput: dict[str, float] = {}
    for bs in (8, 16, 32):
        batch = [val_texts[i % len(val_texts)] for i in range(bs)]
        # Warmup
        predictor.predict_logits(batch)
        predictor.predict_logits(batch)
        t0 = time.perf_counter()
        for _ in range(batch_iters):
            predictor.predict_logits(batch)
        elapsed = time.perf_counter() - t0
        throughput[f"batch_{bs}_sent_per_sec"] = round(float((bs * batch_iters) / max(elapsed, 1e-9)), 2)

    return {
        "validation_metrics": {
            "macro_f1": val_metrics["macro_f1"],
            "accuracy": val_metrics["accuracy"],
            "per_class_f1": val_metrics["per_class_f1"],
        },
        "single_latency_ms": {
            "mean": round(float(np.mean(lat_arr)), 2),
            "p50": round(float(np.percentile(lat_arr, 50)), 2),
            "p95": round(float(np.percentile(lat_arr, 95)), 2),
        },
        "throughput": throughput,
    }


def run_cpu_optimization(
    config_path: str | Path | None = None,
    num_threads: int = 4,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    subset = cfg["dataset"]["subset"]
    proc_dir = resolve_path(cfg["paths"]["processed_dir"]) / subset
    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    onnx_dir = artifacts_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((artifacts_dir / "dataset_metadata.json").read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in meta["id2label"].items()}

    val_df = pd.read_parquet(proc_dir / "validation.parquet")
    val_texts = val_df["text"].map(minimal_clean_transformer).tolist()
    val_labels = val_df["label"].to_numpy()

    indobert_dir = models_dir / "indobert_best"
    max_len = int(cfg["transformer"]["models"]["indobert"]["max_length"])

    # 1. Export ONNX FP32 & ONNX INT8
    onnx_fp32_path = onnx_dir / "indobert_fp32.onnx"
    onnx_int8_path = onnx_dir / "indobert_int8.onnx"
    onnx_info = export_indobert_to_onnx(indobert_dir, onnx_fp32_path, onnx_int8_path, max_length=max_len)

    # 2. Quantize PyTorch INT8 & record disk size
    int8_pt_path = models_dir / "indobert_int8_dynamic.pt"
    quant_engine, pt_int8_size_mb = save_pytorch_int8_artifact(indobert_dir, int8_pt_path)
    fp32_size_mb = dir_size_mb(indobert_dir / "model.safetensors") if (indobert_dir / "model.safetensors").exists() else dir_size_mb(indobert_dir)

    # 3. Initialize predictors with identical thread budget
    pt_fp32 = SentimentPredictor(backend="fp32", model_dir=indobert_dir, max_length=max_len, num_threads=num_threads)
    pt_int8 = SentimentPredictor(backend="int8", model_dir=indobert_dir, max_length=max_len, num_threads=num_threads)
    ort_fp32 = SentimentPredictor(backend="onnx_fp32", model_dir=indobert_dir, onnx_path=onnx_fp32_path, max_length=max_len, num_threads=num_threads)
    ort_int8 = SentimentPredictor(backend="onnx_int8", model_dir=indobert_dir, onnx_path=onnx_int8_path, max_length=max_len, num_threads=num_threads)

    # 4. Verify numerical parity PyTorch FP32 vs ONNX FP32
    parity = verify_fp32_onnx_parity(pt_fp32, ort_fp32, val_texts[:32])

    # 5. Benchmark all 4 variants on CPU
    variants_spec = [
        ("pytorch_fp32", pt_fp32, fp32_size_mb),
        ("pytorch_int8", pt_int8, pt_int8_size_mb),
        ("onnx_fp32", ort_fp32, onnx_info["onnx_fp32_size_mb"]),
        ("onnx_int8", ort_int8, onnx_info["onnx_int8_size_mb"]),
    ]
    variants_out: dict[str, Any] = {}
    for name, pred, size_mb in variants_spec:
        print(f"Benchmarking {name} on CPU (threads={num_threads})...")
        b = benchmark_predictor_cpu(pred, val_texts, val_labels, id2label)
        b["model_size_mb"] = size_mb
        variants_out[name] = b

    # Compute relative deltas vs PyTorch FP32
    ref_f1 = variants_out["pytorch_fp32"]["validation_metrics"]["macro_f1"]
    ref_p50 = variants_out["pytorch_fp32"]["single_latency_ms"]["p50"]
    ref_mean = variants_out["pytorch_fp32"]["single_latency_ms"]["mean"]
    ref_size = variants_out["pytorch_fp32"]["model_size_mb"]

    for name, v in variants_out.items():
        f1 = v["validation_metrics"]["macro_f1"]
        p50 = v["single_latency_ms"]["p50"]
        mean_ms = v["single_latency_ms"]["mean"]
        v["vs_pytorch_fp32"] = {
            "macro_f1_abs_diff": round(f1 - ref_f1, 4),
            "macro_f1_rel_diff_pct": round(100.0 * (f1 - ref_f1) / max(ref_f1, 1e-9), 3),
            "p50_latency_reduction_pct": round(100.0 * (ref_p50 - p50) / max(ref_p50, 1e-9), 2),
            "mean_latency_reduction_pct": round(100.0 * (ref_mean - mean_ms) / max(ref_mean, 1e-9), 2),
            "p50_speedup_x": round(ref_p50 / max(p50, 1e-9), 2),
            "size_reduction_pct": round(100.0 * (ref_size - v["model_size_mb"]) / max(ref_size, 1e-9), 2),
        }

    # Select recommended CPU backend (fastest p50 with <= 0.01 absolute Macro F1 drop)
    eligible = [
        (name, v)
        for name, v in variants_out.items()
        if v["vs_pytorch_fp32"]["macro_f1_abs_diff"] >= -0.01
    ]
    recommended = min(eligible, key=lambda kv: kv[1]["single_latency_ms"]["p50"])[0]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_benchmarked": "validation",
        "test_split_touched": False,
        "cpu_environment": {
            "processor": platform.processor() or platform.machine(),
            "cpu_count_logical": os.cpu_count(),
            "num_threads_used": num_threads,
            "pytorch_version": torch.__version__,
            "pytorch_quant_engine": quant_engine,
            "os": f"{platform.system()} {platform.release()}",
        },
        "fp32_vs_onnx_parity": parity,
        "recommended_cpu_backend": recommended,
        "variants": variants_out,
    }

    out_path = artifacts_dir / "benchmark_cpu.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_cpu_optimization()
    print("\n=== PARITY (PyTorch FP32 vs ONNX FP32) ===")
    print(json.dumps(res["fp32_vs_onnx_parity"], indent=2))
    print("\n=== CPU BENCHMARK SUMMARY (VALIDATION) ===")
    for name, v in res["variants"].items():
        lat = v["single_latency_ms"]
        vs = v["vs_pytorch_fp32"]
        print(
            f"  {name:14s} | Macro F1={v['validation_metrics']['macro_f1']:.4f} ({vs['macro_f1_abs_diff']:+.4f}) | "
            f"p50={lat['p50']:6.2f} ms (p95={lat['p95']:6.2f} ms, -{vs['p50_latency_reduction_pct']:5.1f}%) | "
            f"Size={v['model_size_mb']:6.2f} MB | b32={v['throughput']['batch_32_sent_per_sec']} sent/s"
        )
    print(f"\nRecommended CPU backend: {res['recommended_cpu_backend']}")
