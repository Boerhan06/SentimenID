"""Exploratory Data Analysis (EDA) for SentimenID.

Generates:
- artifacts/eda_stats.json (machine-readable statistics)
- reports/figures/class_distribution.png
- reports/figures/token_length_distribution.png
- reports/eda_summary.md (comprehensive Markdown report grounded in actual data)

Note: Qualitative text examples (slang, negation, noise) are sampled strictly from `train`
to uphold anti-leakage hygiene.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from transformers import AutoTokenizer

from src.config import load_config, resolve_path

# Curated patterns for Indonesian linguistic phenomena audit (strictly descriptive)
INDONESIAN_SLANG_CANDIDATES = [
    "gak", "ga", "nggak", "ngga", "gk", "tdk", "yg", "dgn", "bgt", "banget",
    "aja", "aj", "klo", "kalo", "bisa", "bs", "sdh", "udah", "udh", "blm",
    "belum", "tp", "tapi", "sm", "sama", "dr", "dari", "jd", "jadi", "lg",
    "lagi", "krn", "karena", "utk", "untuk", "org", "orang", "sy", "saya",
    "aku", "gue", "gw", "lu", "lo", "mantul", "mantap", "parah", "zonk",
    "kecewa", "recommended", "rekomen", "worth", "enak", "bosen", "keren",
]
SLANG_ONLY_SET = {
    "gak", "ga", "nggak", "ngga", "gk", "tdk", "yg", "dgn", "bgt", "aja",
    "aj", "klo", "kalo", "bs", "sdh", "udah", "udh", "blm", "tp", "sm",
    "dr", "jd", "lg", "krn", "utk", "org", "sy", "gue", "gw", "lu", "lo",
    "mantul", "zonk", "rekomen", "bosen", "nyesel", "bikin", "emang", "emg",
    "gitu", "gt", "kayak", "kyk", "pake", "bgt", "bgtt", "bgt", "sih", "deh",
    "dong", "kok", "nih", "tuh", "yah", "yaa", "wkwk", "wkwkwk", "haha",
}
NEGATION_WORDS = [
    "tidak", "tak", "bukan", "jangan", "belum", "kurang",
    "gak", "ga", "nggak", "ngga", "gk", "tdk", "blm",
]
NEGATION_RE = re.compile(r"\b(" + "|".join(NEGATION_WORDS) + r")\b", flags=re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}")
EMOJI_OR_SYMBOL_RE = re.compile(r"[^\x00-\x7F]+")
WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


def load_raw_splits(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    subset = cfg["dataset"]["subset"]
    raw_dir = resolve_path(cfg["paths"]["raw_dir"]) / subset
    return {
        split: pd.read_parquet(raw_dir / f"{split}.parquet")
        for split in ("train", "validation", "test")
    }


def compute_class_distribution(dfs: dict[str, pd.DataFrame]) -> dict[str, Any]:
    dist: dict[str, Any] = {}
    for split, df in dfs.items():
        counts = df["label_name"].value_counts()
        total = len(df)
        dist[split] = {
            "total": int(total),
            "counts": {k: int(v) for k, v in counts.items()},
            "percentages": {k: round(100.0 * int(v) / max(total, 1), 2) for k, v in counts.items()},
            "imbalance_ratio_max_min": round(float(counts.max() / max(counts.min(), 1)), 3),
        }
    return dist


def compute_text_lengths(dfs: dict[str, pd.DataFrame]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for split, df in dfs.items():
        char_lens = df["text"].str.len().to_numpy()
        word_lens = df["text"].str.split().str.len().to_numpy()
        stats[split] = {
            "char_length": {
                "mean": round(float(np.mean(char_lens)), 2),
                "median": round(float(np.median(char_lens)), 2),
                "p95": round(float(np.percentile(char_lens, 95)), 2),
                "p99": round(float(np.percentile(char_lens, 99)), 2),
                "max": int(np.max(char_lens)),
            },
            "word_length": {
                "mean": round(float(np.mean(word_lens)), 2),
                "median": round(float(np.median(word_lens)), 2),
                "p95": round(float(np.percentile(word_lens, 95)), 2),
                "p99": round(float(np.percentile(word_lens, 99)), 2),
                "max": int(np.max(word_lens)),
            },
        }
    return stats


def compute_tokenizer_lengths(
    dfs: dict[str, pd.DataFrame],
    tokenizers_cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """Compute actual token lengths (including special tokens) with each model's native tokenizer."""
    max_lengths = tokenizers_cfg.get("max_lengths_to_audit", [128, 256])
    model_names = {
        "indobert": tokenizers_cfg["indobert"],
        "distilbert_multi": tokenizers_cfg["distilbert_multi"],
    }
    token_stats: dict[str, Any] = {}
    raw_arrays: dict[str, dict[str, np.ndarray]] = {}

    for key, pretrained_id in model_names.items():
        tok = AutoTokenizer.from_pretrained(pretrained_id)
        token_stats[key] = {"pretrained_id": pretrained_id, "splits": {}}
        raw_arrays[key] = {}

        for split, df in dfs.items():
            texts = df["text"].tolist()
            # Tokenize in batches without truncation to measure true token counts (with [CLS]/[SEP])
            lengths: list[int] = []
            batch_size = 512
            for i in range(0, len(texts), batch_size):
                enc = tok(
                    texts[i : i + batch_size],
                    add_special_tokens=True,
                    truncation=False,
                    padding=False,
                )
                lengths.extend(len(ids) for ids in enc["input_ids"])

            arr = np.array(lengths, dtype=np.int32)
            raw_arrays[key][split] = arr

            trunc_pcts = {
                str(ml): round(100.0 * float(np.mean(arr > ml)), 3) for ml in max_lengths
            }
            trunc_counts = {str(ml): int(np.sum(arr > ml)) for ml in max_lengths}

            token_stats[key]["splits"][split] = {
                "mean": round(float(np.mean(arr)), 2),
                "median": round(float(np.median(arr)), 2),
                "p90": round(float(np.percentile(arr, 90)), 2),
                "p95": round(float(np.percentile(arr, 95)), 2),
                "p99": round(float(np.percentile(arr, 99)), 2),
                "max": int(np.max(arr)),
                "exceeds_count": trunc_counts,
                "exceeds_pct": trunc_pcts,
            }

    return token_stats, raw_arrays


def analyze_linguistic_phenomena(train_df: pd.DataFrame) -> dict[str, Any]:
    """Analyze Indonesian slang, abbreviations, negation, emoji/symbols, and noise on train split."""
    texts = train_df["text"].tolist()
    n = len(texts)

    slang_counter: Counter[str] = Counter()
    neg_examples: list[dict[str, str]] = []
    slang_examples: list[dict[str, str]] = []
    noise_examples: list[dict[str, str]] = []

    counts = {
        "has_negation": 0,
        "has_url": 0,
        "has_mention": 0,
        "has_hashtag": 0,
        "has_repeated_chars": 0,
        "has_non_ascii_or_emoji": 0,
        "has_slang_token": 0,
    }

    for row in train_df.itertuples(index=False):
        t = str(row.text)
        lbl = str(row.label_name)
        tokens = [w.lower() for w in WORD_RE.findall(t)]
        found_slang = [w for w in tokens if w in SLANG_ONLY_SET]
        if found_slang:
            counts["has_slang_token"] += 1
            slang_counter.update(found_slang)
            if len(slang_examples) < 5 and len(t) <= 180:
                slang_examples.append({"label": lbl, "text": t, "slang_tokens": ", ".join(sorted(set(found_slang)))})

        if NEGATION_RE.search(t):
            counts["has_negation"] += 1
            if len(neg_examples) < 5 and len(t) <= 180:
                neg_examples.append({"label": lbl, "text": t})

        has_url = bool(URL_RE.search(t))
        has_mention = bool(MENTION_RE.search(t))
        has_hashtag = bool(HASHTAG_RE.search(t))
        has_rep = bool(REPEATED_CHAR_RE.search(t))
        has_non_ascii = bool(EMOJI_OR_SYMBOL_RE.search(t))

        counts["has_url"] += int(has_url)
        counts["has_mention"] += int(has_mention)
        counts["has_hashtag"] += int(has_hashtag)
        counts["has_repeated_chars"] += int(has_rep)
        counts["has_non_ascii_or_emoji"] += int(has_non_ascii)

        if (has_rep or has_non_ascii or has_url) and len(noise_examples) < 5 and len(t) <= 180:
            flags = []
            if has_rep:
                flags.append("repeated_chars")
            if has_non_ascii:
                flags.append("non_ascii/emoji")
            if has_url:
                flags.append("url")
            noise_examples.append({"label": lbl, "text": t, "flags": ", ".join(flags)})

    rates_pct = {k: round(100.0 * v / max(n, 1), 2) for k, v in counts.items()}
    return {
        "split_audited": "train",
        "total_train_samples": n,
        "phenomena_counts": counts,
        "phenomena_pct": rates_pct,
        "top_20_slang_tokens": slang_counter.most_common(20),
        "examples": {
            "negation": neg_examples,
            "slang": slang_examples,
            "noise_and_symbols": noise_examples,
        },
    }


def plot_class_distribution(class_dist: dict[str, Any], out_path: Path) -> None:
    rows = []
    for split, info in class_dist.items():
        for lbl, pct in info["percentages"].items():
            rows.append({"Split": split, "Label": lbl, "Percentage (%)": pct, "Count": info["counts"][lbl]})
    df_plot = pd.DataFrame(rows)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = ["positive", "neutral", "negative"]
    present_order = [c for c in order if c in df_plot["Label"].unique()] or sorted(df_plot["Label"].unique())
    sns.barplot(data=df_plot, x="Split", y="Percentage (%)", hue="Label", hue_order=present_order, ax=ax)
    ax.set_title("SentimenID — Class Distribution Across Splits (%)")
    ax.set_ylim(0, 75)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=8, padding=2)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_token_lengths(raw_arrays: dict[str, dict[str, np.ndarray]], out_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    titles = {
        "indobert": "IndoBERT (`indobert-base-p1`) Token Lengths",
        "distilbert_multi": "DistilBERT Multilingual Token Lengths",
    }
    for ax, (key, title) in zip(axes, titles.items()):
        for split, color in [("train", "#2563eb"), ("validation", "#f59e0b"), ("test", "#10b981")]:
            arr = raw_arrays[key][split]
            clipped = np.clip(arr, 0, 300)
            sns.kdeplot(clipped, ax=ax, label=f"{split} (p95={int(np.percentile(arr, 95))})", color=color, linewidth=1.8)
        ax.axvline(128, color="#dc2626", linestyle="--", linewidth=1.3, label="max_length=128")
        ax.axvline(256, color="#7c3aed", linestyle=":", linewidth=1.3, label="max_length=256")
        ax.set_title(title)
        ax.set_xlabel("Token Count (clipped at 300 for display)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Density")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_eda_markdown(
    metadata: dict[str, Any],
    dup_audit: dict[str, Any],
    eda_stats: dict[str, Any],
    threshold_pct: float,
) -> str:
    lines: list[str] = []
    lines.append("# Laporan EDA — SentimenID (IndoNLU SmSA)")
    lines.append("")
    lines.append("## 1. Metadata & Verifikasi Dataset")
    lines.append(f"- **Dataset ID:** `{metadata['dataset_id']}` (subset: `{metadata['subset']}` — {metadata['task_name']})")
    lines.append(f"- **Revision / Format:** `{metadata['revision']}` (Parquet commit: `{metadata['hf_metadata'].get('parquet_sha', 'N/A')}`; Main commit: `{metadata['hf_metadata'].get('main_sha', 'N/A')}`)")
    lines.append(f"- **Lisensi (Hugging Face Card):** `{metadata['hf_metadata'].get('license', 'unknown')}`")
    lines.append(f"- **Waktu Unduh (UTC):** `{metadata['downloaded_at_utc']}`")
    lines.append(f"- **Pemetaan Label (`id2label`):** `{metadata['id2label']}`")
    lines.append(f"- **Jumlah Sampel Raw:** train = **{metadata['split_counts_raw']['train']}**, validation = **{metadata['split_counts_raw']['validation']}**, test = **{metadata['split_counts_raw']['test']}**")
    lines.append("")

    lines.append("## 2. Distribusi Kelas & Imbalance")
    lines.append("")
    lines.append("| Split | Total | Positive | Neutral | Negative | Imbalance Ratio (max/min) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for split in ("train", "validation", "test"):
        d = eda_stats["class_distribution"][split]
        pos = f"{d['counts'].get('positive', 0)} ({d['percentages'].get('positive', 0)}%)"
        neu = f"{d['counts'].get('neutral', 0)} ({d['percentages'].get('neutral', 0)}%)"
        neg = f"{d['counts'].get('negative', 0)} ({d['percentages'].get('negative', 0)}%)"
        lines.append(f"| `{split}` | {d['total']} | {pos} | {neu} | {neg} | {d['imbalance_ratio_max_min']}x |")
    lines.append("")
    lines.append("![Class Distribution](figures/class_distribution.png)")
    lines.append("")

    lines.append("## 3. Distribusi Panjang Teks & Audit Truncation Tokenizer")
    lines.append("")
    lines.append("### Panjang Karakter & Kata")
    lines.append("| Split | Char Mean | Char Median | Char P95 | Char Max | Word Mean | Word P95 | Word Max |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for split in ("train", "validation", "test"):
        c = eda_stats["text_lengths"][split]["char_length"]
        w = eda_stats["text_lengths"][split]["word_length"]
        lines.append(f"| `{split}` | {c['mean']} | {c['median']} | {c['p95']} | {c['max']} | {w['mean']} | {w['p95']} | {w['max']} |")
    lines.append("")

    lines.append("### Panjang Token (Tokenizer Asli Model)")
    lines.append("| Model Tokenizer | Split | Mean | Median | P95 | P99 | Max | >128 Token | >256 Token |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    need_256_ablation = False
    for model_key, m_info in eda_stats["token_lengths"].items():
        for split in ("train", "validation", "test"):
            s = m_info["splits"][split]
            gt128_pct = s["exceeds_pct"]["128"]
            gt256_pct = s["exceeds_pct"]["256"]
            if gt128_pct > threshold_pct:
                need_256_ablation = True
            lines.append(
                f"| `{m_info['pretrained_id']}` | `{split}` | {s['mean']} | {s['median']} | "
                f"{s['p95']} | {s['p99']} | {s['max']} | "
                f"{s['exceeds_count']['128']} ({gt128_pct}%) | {s['exceeds_count']['256']} ({gt256_pct}%) |"
            )
    lines.append("")
    if need_256_ablation:
        lines.append(
            f"> **Keputusan `max_length`:** Persentase sampel yang melebihi `128` token melampaui ambang batas **{threshold_pct}%** "
            "pada setidaknya satu split/tokenizer. Sesuai aturan anti-silent-truncation, **wajib dilakukan uji banding `max_length=128` vs `256` pada `validation` set** di Tahap 2 sebelum mengunci konfigurasi final."
        )
    else:
        lines.append(
            f"> **Keputusan `max_length`:** Persentase sampel yang melebihi `128` token berada di bawah **{threshold_pct}%** pada seluruh split dan kedua tokenizer, sehingga `max_length=128` aman digunakan sebagai default (dengan tetap mendokumentasikan persentase aktual di atas)."
        )
    lines.append("")
    lines.append("![Token Length Distribution](figures/token_length_distribution.png)")
    lines.append("")

    lines.append("## 4. Audit Duplikat (Intra-Split & Cross-Split) + Konflik Label")
    lines.append("")
    lines.append("### Intra-Split")
    lines.append("| Split | Total | Empty | Exact Dup Rows | Exact Conflict Texts | Norm Dup Rows | Norm Conflict Texts |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for split in ("train", "validation", "test"):
        d = dup_audit["intra_split"][split]
        lines.append(
            f"| `{split}` | {d['total_rows']} | {d['empty_or_whitespace_rows']} | "
            f"{d['exact_duplicate_rows']} ({d['exact_duplicate_pct']}%) | {d['exact_label_conflict_texts']} | "
            f"{d['normalized_duplicate_rows']} ({d['normalized_duplicate_pct']}%) | {d['normalized_label_conflict_texts']} |"
        )
    lines.append("")

    lines.append("### Cross-Split")
    lines.append("| Pair | Exact Overlap (Unique) | Exact Rows in Right | Exact Label Conflicts | Norm Overlap (Unique) | Norm Rows in Right | Norm Label Conflicts |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for pair_key, d in dup_audit["cross_split"].items():
        lines.append(
            f"| `{pair_key}` | {d['exact_overlap_unique_texts']} | {d['exact_overlap_rows_in_right']} | "
            f"{d['exact_label_conflicts']} | {d['normalized_overlap_unique_texts']} | "
            f"{d['normalized_overlap_rows_in_right']} | {d['normalized_label_conflicts']} |"
        )
    lines.append("")
    dedup = metadata["dedup_summary"]
    lines.append(
        f"**Keputusan Deduplikasi (`{dedup['policy']}`):** "
        f"Menghapus {dedup['train_rows_removed']} baris duplikat/konflik di `train` "
        f"({dedup['train_rows_before']} → {dedup['train_rows_after']} baris). "
        f"Split `validation` (`modified={dedup['validation_modified']}`) dan `test` (`modified={dedup['test_modified']}`) "
        "dibiarkan utuh agar angka benchmark tetap jujur dan dapat dibandingkan dengan publikasi IndoNLU."
    )
    lines.append("")

    lines.append("## 5. Fenomena Kebahasaan Indonesia (Audit pada Split `train`)")
    ling = eda_stats["linguistic_phenomena"]
    lines.append("")
    lines.append("| Fenomena | Jumlah Kalimat (`train`) | Persentase |")
    lines.append("| :--- | ---: | ---: |")
    for k, v in ling["phenomena_counts"].items():
        lines.append(f"| `{k}` | {v} | {ling['phenomena_pct'][k]}% |")
    lines.append("")
    top_slang = ", ".join(f"`{tok}` ({cnt})" for tok, cnt in ling["top_20_slang_tokens"])
    lines.append(f"**Top-20 Kata Gaul / Singkatan Terdeteksi di `train`:** {top_slang}")
    lines.append("")

    lines.append("### Contoh Kalimat dengan Negasi (`train`)")
    for ex in ling["examples"]["negation"]:
        lines.append(f"- **[{ex['label']}]** {ex['text']}")
    lines.append("")

    lines.append("### Contoh Kalimat dengan Bahasa Gaul / Singkatan (`train`)")
    for ex in ling["examples"]["slang"]:
        lines.append(f"- **[{ex['label']}]** ({ex['slang_tokens']}): {ex['text']}")
    lines.append("")

    lines.append("### Contoh Noise / Karakter Berulang / Non-ASCII (`train`)")
    for ex in ling["examples"]["noise_and_symbols"]:
        lines.append(f"- **[{ex['label']}]** ({ex['flags']}): {ex['text']}")
    lines.append("")

    return "\n".join(lines)


def run_eda(config_path: str | Path | None = None) -> dict[str, Any]:
    cfg = load_config(config_path)
    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((artifacts_dir / "dataset_metadata.json").read_text(encoding="utf-8"))
    dup_audit = json.loads((artifacts_dir / "duplicate_audit.json").read_text(encoding="utf-8"))
    dfs = load_raw_splits(cfg)

    class_dist = compute_class_distribution(dfs)
    text_lengths = compute_text_lengths(dfs)
    token_lengths, raw_token_arrays = compute_tokenizer_lengths(dfs, cfg["tokenizers"])
    linguistic = analyze_linguistic_phenomena(dfs["train"])

    eda_stats = {
        "class_distribution": class_dist,
        "text_lengths": text_lengths,
        "token_lengths": token_lengths,
        "linguistic_phenomena": linguistic,
    }

    plot_class_distribution(class_dist, figures_dir / "class_distribution.png")
    plot_token_lengths(raw_token_arrays, figures_dir / "token_length_distribution.png")

    (artifacts_dir / "eda_stats.json").write_text(
        json.dumps(eda_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = render_eda_markdown(
        metadata=metadata,
        dup_audit=dup_audit,
        eda_stats=eda_stats,
        threshold_pct=float(cfg["tokenizers"].get("truncation_alert_threshold_pct", 2.0)),
    )
    (reports_dir / "eda_summary.md").write_text(md, encoding="utf-8")
    return eda_stats


if __name__ == "__main__":
    stats = run_eda()
    print("EDA complete. Saved reports/eda_summary.md, artifacts/eda_stats.json, and figures.")
    for m_key, m_info in stats["token_lengths"].items():
        print(f"Tokenizer {m_key}:")
        for sp, sp_info in m_info["splits"].items():
            print(f"  {sp}: mean={sp_info['mean']}, p95={sp_info['p95']}, >128={sp_info['exceeds_pct']['128']}%, >256={sp_info['exceeds_pct']['256']}%")
