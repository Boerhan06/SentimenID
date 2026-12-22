"""Dataset download, license verification, adapter support (SmSA / EmoT), and duplicate audit.

Strict anti-leakage rules:
- Validation and test splits are NEVER used for tuning or deduplicating test targets.
- Duplicate audit reports both exact and normalized matches (intra-split and cross-split)
  along with label conflicts.
"""

from __future__ import annotations

import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import DatasetDict, load_dataset

from src.config import load_config, resolve_path

# Supported IndoNLU subset adapters (fallback to EmoT if SmSA is unavailable)
SUBSET_ADAPTERS: dict[str, dict[str, Any]] = {
    "smsa": {
        "task_name": "Indonesian Sentiment Analysis (SmSA)",
        "text_column": "text",
        "label_column": "label",
        "fallback_label_names": {0: "positive", 1: "neutral", 2: "negative"},
    },
    "emot": {
        "task_name": "Indonesian Emotion Classification (EmoT)",
        "text_column": "tweet",
        "label_column": "label",
        "fallback_label_names": {0: "anger", 1: "fear", 2: "happy", 3: "love", 4: "sadness"},
    },
}

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalize_for_dedup(text: str) -> str:
    """Normalize text for near-duplicate auditing: lowercase, strip punctuation & extra whitespace."""
    if not isinstance(text, str):
        return ""
    s = text.lower().strip()
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def minimal_clean_transformer(text: str) -> str:
    """Minimal cleaning safe for transformer models: preserve stopwords, negation, and morphology."""
    if not isinstance(text, str):
        return ""
    return _WS_RE.sub(" ", text).strip()


def fetch_hf_repo_metadata(repo_id: str) -> dict[str, Any]:
    """Query Hugging Face Hub API for repository commit SHA, license, and card metadata."""
    url = f"https://huggingface.co/api/datasets/{repo_id}"
    meta: dict[str, Any] = {
        "repo_id": repo_id,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        with urllib.request.urlopen(url, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        card = payload.get("cardData", {}) or {}
        meta["main_sha"] = payload.get("sha")
        meta["license"] = card.get("license", payload.get("license", "unknown"))
        meta["language"] = card.get("language", [])
        meta["task_categories"] = card.get("task_categories", [])
        meta["downloads"] = payload.get("downloads")
        meta["status"] = "ok"
    except Exception as exc:
        meta["status"] = f"warning: metadata fetch failed ({exc})"

    # Also check refs/convert/parquet commit SHA
    refs_url = f"https://huggingface.co/api/datasets/{repo_id}/refs"
    try:
        with urllib.request.urlopen(refs_url, timeout=20) as resp:
            refs = json.loads(resp.read().decode("utf-8"))
        for conv in refs.get("converts", []):
            if conv.get("name") == "parquet":
                meta["parquet_ref"] = conv.get("ref")
                meta["parquet_sha"] = conv.get("targetCommit")
    except Exception:
        pass

    return meta


def load_indonlu_dataset(
    repo_id: str = "indonlp/indonlu",
    subset: str = "smsa",
    revision: str = "refs/convert/parquet",
) -> tuple[DatasetDict, dict[int, str]]:
    """Load IndoNLU SmSA (or EmoT fallback) directly from Parquet branch on Hugging Face.

    Using `refs/convert/parquet` avoids legacy loading-script breakage in `datasets>=3.0/4.0`.
    """
    if subset not in SUBSET_ADAPTERS:
        raise ValueError(f"Unsupported subset '{subset}'. Supported: {list(SUBSET_ADAPTERS)}")

    adapter = SUBSET_ADAPTERS[subset]
    data_files = {
        "train": f"hf://datasets/{repo_id}@{revision}/{subset}/train/*.parquet",
        "validation": f"hf://datasets/{repo_id}@{revision}/{subset}/validation/*.parquet",
        "test": f"hf://datasets/{repo_id}@{revision}/{subset}/test/*.parquet",
    }
    ds = load_dataset("parquet", data_files=data_files)

    # Standardize column names if fallback subset uses different text column (e.g. 'tweet' in EmoT)
    src_text_col = adapter["text_column"]
    if src_text_col != "text" and src_text_col in ds["train"].column_names:
        ds = ds.rename_column(src_text_col, "text")

    # Extract integer-to-label mapping from ClassLabel feature if present
    label_feature = ds["train"].features.get("label")
    if hasattr(label_feature, "names") and label_feature.names:
        id2label = {i: name for i, name in enumerate(label_feature.names)}
    else:
        id2label = dict(adapter["fallback_label_names"])

    return ds, id2label


def dataset_to_dataframes(ds: DatasetDict, id2label: dict[int, str]) -> dict[str, pd.DataFrame]:
    """Convert Hugging Face DatasetDict splits into pandas DataFrames with label names."""
    dfs: dict[str, pd.DataFrame] = {}
    for split in ("train", "validation", "test"):
        df = ds[split].to_pandas()
        df["text"] = df["text"].fillna("").astype(str)
        df["label"] = df["label"].astype(int)
        df["label_name"] = df["label"].map(id2label)
        df["text_norm"] = df["text"].map(normalize_for_dedup)
        dfs[split] = df
    return dfs


def audit_duplicates(dfs: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Audit intra-split and cross-split duplicates (exact & normalized) and label conflicts."""
    report: dict[str, Any] = {"intra_split": {}, "cross_split": {}}

    for split, df in dfs.items():
        n_total = len(df)
        exact_dup_rows = int(df.duplicated(subset=["text"], keep="first").sum())
        norm_dup_rows = int(df.duplicated(subset=["text_norm"], keep="first").sum())

        # Label conflicts: texts that appear with >1 distinct label
        exact_label_nunique = df.groupby("text")["label"].nunique()
        exact_conflicts = int((exact_label_nunique > 1).sum())
        norm_label_nunique = df.groupby("text_norm")["label"].nunique()
        norm_conflicts = int((norm_label_nunique > 1).sum())

        empty_rows = int((df["text"].str.strip() == "").sum())

        report["intra_split"][split] = {
            "total_rows": n_total,
            "empty_or_whitespace_rows": empty_rows,
            "exact_duplicate_rows": exact_dup_rows,
            "exact_duplicate_pct": round(100.0 * exact_dup_rows / max(n_total, 1), 3),
            "exact_unique_texts": int(df["text"].nunique()),
            "exact_label_conflict_texts": exact_conflicts,
            "normalized_duplicate_rows": norm_dup_rows,
            "normalized_duplicate_pct": round(100.0 * norm_dup_rows / max(n_total, 1), 3),
            "normalized_unique_texts": int(df["text_norm"].nunique()),
            "normalized_label_conflict_texts": norm_conflicts,
        }

    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    for left, right in pairs:
        df_l, df_r = dfs[left], dfs[right]
        pair_key = f"{left}_vs_{right}"

        # Exact overlap
        exact_set_l = set(df_l["text"])
        exact_set_r = set(df_r["text"])
        exact_overlap_texts = exact_set_l & exact_set_r
        exact_overlap_rows_in_right = int(df_r["text"].isin(exact_overlap_texts).sum())

        # Normalized overlap
        norm_set_l = set(df_l["text_norm"])
        norm_set_r = set(df_r["text_norm"])
        norm_overlap_texts = norm_set_l & norm_set_r
        norm_overlap_rows_in_right = int(df_r["text_norm"].isin(norm_overlap_texts).sum())

        # Cross-split label conflicts on overlapping texts
        exact_conflicts = 0
        if exact_overlap_texts:
            lbl_l = df_l[df_l["text"].isin(exact_overlap_texts)].groupby("text")["label"].apply(set)
            lbl_r = df_r[df_r["text"].isin(exact_overlap_texts)].groupby("text")["label"].apply(set)
            for txt in exact_overlap_texts:
                if lbl_l.get(txt, set()) != lbl_r.get(txt, set()):
                    exact_conflicts += 1

        norm_conflicts = 0
        if norm_overlap_texts:
            lbl_l = (
                df_l[df_l["text_norm"].isin(norm_overlap_texts)]
                .groupby("text_norm")["label"]
                .apply(set)
            )
            lbl_r = (
                df_r[df_r["text_norm"].isin(norm_overlap_texts)]
                .groupby("text_norm")["label"]
                .apply(set)
            )
            for txt in norm_overlap_texts:
                if lbl_l.get(txt, set()) != lbl_r.get(txt, set()):
                    norm_conflicts += 1

        report["cross_split"][pair_key] = {
            "exact_overlap_unique_texts": len(exact_overlap_texts),
            "exact_overlap_rows_in_right": exact_overlap_rows_in_right,
            "exact_label_conflicts": exact_conflicts,
            "normalized_overlap_unique_texts": len(norm_overlap_texts),
            "normalized_overlap_rows_in_right": norm_overlap_rows_in_right,
            "normalized_label_conflicts": norm_conflicts,
        }

    return report


def apply_dedup_policy(
    dfs: dict[str, pd.DataFrame],
    policy: str = "dedup_train_intra",
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Apply documented deduplication policy WITHOUT ever touching test (or modifying val targets).

    Policies:
    - 'none': keep all splits unchanged.
    - 'dedup_train_intra': drop exact duplicate texts within train (keeping first); if a text
      has conflicting labels in train, drop conflicting rows to avoid noisy supervision.
      Validation and test are untouched.
    - 'dedup_train_and_remove_cross_val': same as above plus remove train rows whose normalized
      text overlaps with validation (still never inspecting test!).
    """
    out = {k: v.copy() for k, v in dfs.items()}
    train_before = len(out["train"])
    summary: dict[str, Any] = {
        "policy": policy,
        "train_rows_before": train_before,
        "validation_modified": False,
        "test_modified": False,
    }

    if policy == "none":
        summary["train_rows_after"] = train_before
        summary["train_rows_removed"] = 0
        return out, summary

    if policy in ("dedup_train_intra", "dedup_train_and_remove_cross_val"):
        df_tr = out["train"]
        # Identify exact-text label conflicts inside train
        conflict_texts = set(
            df_tr.groupby("text")["label"].nunique().loc[lambda s: s > 1].index
        )
        n_conflict_rows = int(df_tr["text"].isin(conflict_texts).sum())
        df_tr = df_tr[~df_tr["text"].isin(conflict_texts)]
        df_tr = df_tr.drop_duplicates(subset=["text"], keep="first")

        n_cross_val_removed = 0
        if policy == "dedup_train_and_remove_cross_val":
            val_norms = set(out["validation"]["text_norm"])
            mask = df_tr["text_norm"].isin(val_norms)
            n_cross_val_removed = int(mask.sum())
            df_tr = df_tr[~mask]

        out["train"] = df_tr.reset_index(drop=True)
        summary["train_conflict_rows_removed"] = n_conflict_rows
        summary["train_cross_val_rows_removed"] = n_cross_val_removed
        summary["train_rows_after"] = len(out["train"])
        summary["train_rows_removed"] = train_before - len(out["train"])
        return out, summary

    raise ValueError(f"Unknown dedup_policy: {policy}")


def prepare_data(config_path: str | Path | None = None) -> dict[str, Any]:
    """Run full data verification, download, duplicate audit, and save local processed parquet splits."""
    cfg = load_config(config_path)
    ds_cfg = cfg["dataset"]
    paths_cfg = cfg["paths"]

    repo_id = ds_cfg["repo_id"]
    subset = ds_cfg["subset"]
    revision = ds_cfg["revision"]
    policy = ds_cfg.get("dedup_policy", "dedup_train_intra")

    hf_meta = fetch_hf_repo_metadata(repo_id)
    ds, id2label = load_indonlu_dataset(repo_id=repo_id, subset=subset, revision=revision)
    raw_dfs = dataset_to_dataframes(ds, id2label)
    dup_audit = audit_duplicates(raw_dfs)
    clean_dfs, dedup_summary = apply_dedup_policy(raw_dfs, policy=policy)

    # Save raw and processed parquet files locally (gitignored)
    raw_dir = resolve_path(paths_cfg["raw_dir"]) / subset
    proc_dir = resolve_path(paths_cfg["processed_dir"]) / subset
    artifacts_dir = resolve_path(paths_cfg["artifacts_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    split_counts_raw: dict[str, int] = {}
    split_counts_processed: dict[str, int] = {}
    samples_per_class: dict[str, list[str]] = {}

    for split in ("train", "validation", "test"):
        raw_dfs[split][["text", "label", "label_name"]].to_parquet(
            raw_dir / f"{split}.parquet", index=False
        )
        clean_dfs[split][["text", "label", "label_name"]].to_parquet(
            proc_dir / f"{split}.parquet", index=False
        )
        split_counts_raw[split] = len(raw_dfs[split])
        split_counts_processed[split] = len(clean_dfs[split])

    for lbl_id, lbl_name in sorted(id2label.items()):
        sub = raw_dfs["train"][raw_dfs["train"]["label"] == lbl_id]["text"].head(3).tolist()
        samples_per_class[f"{lbl_id}:{lbl_name}"] = sub

    metadata = {
        "dataset_id": repo_id,
        "subset": subset,
        "task_name": SUBSET_ADAPTERS[subset]["task_name"],
        "revision": revision,
        "hf_metadata": hf_meta,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "id2label": {str(k): v for k, v in id2label.items()},
        "label2id": {v: k for k, v in id2label.items()},
        "split_counts_raw": split_counts_raw,
        "split_counts_processed": split_counts_processed,
        "dedup_summary": dedup_summary,
        "samples_per_class_train": samples_per_class,
    }

    meta_path = artifacts_dir / "dataset_metadata.json"
    dup_path = artifacts_dir / "duplicate_audit.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    dup_path.write_text(json.dumps(dup_audit, indent=2, ensure_ascii=False), encoding="utf-8")

    return {"metadata": metadata, "duplicate_audit": dup_audit}


if __name__ == "__main__":
    result = prepare_data()
    print("=== DATASET METADATA ===")
    print(json.dumps(result["metadata"], indent=2, ensure_ascii=False))
    print("\n=== DUPLICATE AUDIT ===")
    print(json.dumps(result["duplicate_audit"], indent=2, ensure_ascii=False))
