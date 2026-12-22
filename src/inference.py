"""Unified inference wrapper for SentimenID supporting PyTorch FP32, PyTorch int8, ONNX, and Baseline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from src.data_prep import minimal_clean_transformer


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def detect_torch_quant_engine() -> str:
    """Detect supported PyTorch CPU quantization engine (fbgemm on x86, qnnpack on ARM)."""
    import torch

    supported = list(torch.backends.quantized.supported_engines)
    for preferred in ("fbgemm", "x86", "qnnpack", "onednn"):
        if preferred in supported:
            torch.backends.quantized.engine = preferred
            return preferred
    return torch.backends.quantized.engine


class SentimentPredictor:
    """Unified CPU sentiment predictor across `fp32`, `int8`, `onnx`, and `baseline` backends."""

    def __init__(
        self,
        backend: str = "onnx",
        model_dir: str | Path = "artifacts/models/indobert_best",
        onnx_path: str | Path | None = None,
        baseline_path: str | Path = "artifacts/models/baseline_tfidf_lr.joblib",
        max_length: int = 128,
        num_threads: int | None = None,
    ) -> None:
        self.backend = backend.lower()
        self.model_dir = Path(model_dir)
        self.onnx_path = Path(onnx_path) if onnx_path else None
        self.baseline_path = Path(baseline_path)
        self.max_length = int(max_length)
        self.num_threads = num_threads or min(4, os.cpu_count() or 1)
        self.id2label: dict[int, str] = {0: "positive", 1: "neutral", 2: "negative"}
        self.model_name: str = "indobenchmark/indobert-base-p1"

        self._tokenizer: Any = None
        self._torch_model: Any = None
        self._ort_session: Any = None
        self._ort_input_names: list[str] = []
        self._baseline_pipe: Any = None

        self._load()

    def _load(self) -> None:
        if self.backend == "baseline":
            import joblib

            self._baseline_pipe = joblib.load(self.baseline_path)
            self.model_name = "tfidf-logreg-baseline"
            return

        from transformers import AutoConfig, AutoTokenizer

        cfg = AutoConfig.from_pretrained(str(self.model_dir))
        if getattr(cfg, "id2label", None):
            self.id2label = {int(k): v for k, v in cfg.id2label.items()}
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))

        if self.backend in ("fp32", "int8"):
            import torch
            from transformers import AutoModelForSequenceClassification

            torch.set_num_threads(self.num_threads)
            model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
            model.eval()
            if self.backend == "int8":
                detect_torch_quant_engine()
                quant_fn = getattr(torch.ao.quantization, "quantize_dynamic", None) or torch.quantization.quantize_dynamic
                model = quant_fn(model, {torch.nn.Linear}, dtype=torch.qint8)
            self._torch_model = model
        elif self.backend in ("onnx", "onnx_fp32", "onnx_int8"):
            import onnxruntime as ort

            if self.onnx_path is None:
                default_name = "indobert_fp32.onnx" if self.backend == "onnx_fp32" else "indobert_int8.onnx"
                self.onnx_path = Path("artifacts/onnx") / default_name
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.num_threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._ort_session = ort.InferenceSession(
                str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._ort_input_names = [inp.name for inp in self._ort_session.get_inputs()]
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def predict_logits(self, texts: list[str]) -> np.ndarray:
        if self.backend == "baseline":
            probs = self._baseline_pipe.predict_proba(texts)
            return np.log(np.clip(probs, 1e-12, 1.0))

        cleaned = [minimal_clean_transformer(t) for t in texts]
        if self.backend in ("fp32", "int8"):
            import torch

            enc = self._tokenizer(
                cleaned,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self._torch_model(**enc).logits.cpu().numpy()
            return logits

        enc_np = self._tokenizer(
            cleaned,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        ort_inputs = {
            name: enc_np[name].astype(np.int64)
            for name in self._ort_input_names
            if name in enc_np
        }
        outputs = self._ort_session.run(None, ort_inputs)
        return np.asarray(outputs[0], dtype=np.float32)

    def predict(self, texts: list[str], batch_size: int = 32) -> list[dict[str, Any]]:
        if not texts:
            return []

        all_probs: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            if self.backend == "baseline":
                probs = self._baseline_pipe.predict_proba(chunk)
            else:
                logits = self.predict_logits(chunk)
                probs = softmax_np(logits)
            all_probs.append(probs)

        probs_arr = np.concatenate(all_probs, axis=0)
        preds = np.argmax(probs_arr, axis=-1)
        results: list[dict[str, Any]] = []
        for idx in range(len(texts)):
            row_probs = probs_arr[idx]
            pred_id = int(preds[idx])
            results.append(
                {
                    "label": self.id2label[pred_id],
                    "confidence": round(float(row_probs[pred_id]), 6),
                    "scores": {
                        self.id2label[c_id]: round(float(row_probs[c_id]), 6)
                        for c_id in sorted(self.id2label.keys())
                    },
                }
            )
        return results
