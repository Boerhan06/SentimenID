<div align="center">

# 🇮🇩 SentimenID

**End-to-End Indonesian Sentiment Classification — Reproducible IndoBERT Fine-Tuning, Systematic Error Analysis, ONNX INT8 CPU Optimization, FastAPI Serving & Streamlit Web App**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/IndoBERT-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/indobenchmark/indobert-base-p1)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-INT8_CPU-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Batch_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web_Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/pytest-21%2F21_passed-16a34a?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![License: MIT](https://img.shields.io/badge/Dataset_License-MIT-64748b?style=for-the-badge)](https://huggingface.co/datasets/indonlp/indonlu)

[Highlights](#-key-highlights) • [Architecture](#-system-architecture) • [Benchmarks](#-model-comparison--benchmarks) • [Web App & API](#-web-app--rest-api-demo) • [Reports](#-reports--learning-guides) • [Quickstart](#-quickstart)

</div>

---

## ✨ Key Highlights

| Metric | Result | Context |
| :--- | :--- | :--- |
| **IndoBERT Validation Macro F1** | **`0.9169 ± 0.0092`** | Mean of 3 seeds (`42, 123, 2025`, `ddof=1`), best seed `0.9273` (`+7.01` pts vs TF-IDF) |
| **IndoBERT Final Test Macro F1** | **`0.9000`** | Evaluated **once** on locked `test` (`n=500`), **`+18.52` pts** above TF-IDF under shift |
| **CPU Latency Reduction (`onnx_int8`)** | **`57.10 ms`** (**`-75.9%`**) | Down from `237.21 ms` PyTorch FP32 (`4.15×` speedup, `0.00` F1 loss: `+0.0001`) |
| **Model Compression (`onnx_int8`)** | **`119.52 MB`** (**`-74.8%`**) | Down from `474.74 MB` FP32 with `100.0%` FP32→ONNX argmax parity (`max diff 2e-6`) |
| **Error Analysis Audited** | **`64 / 64` errors** | Full validation error audit across 6 linguistic/data categories |
| **Production Readiness** | **FastAPI + Streamlit** | Live batch REST API (`/health`, `/predict`) + interactive Web UI + `21/21` `pytest` |

---

## 🧭 System Architecture

```mermaid
flowchart LR
    A["IndoNLU SmSA\n(HF Parquet)"] --> B["Data Hygiene\n(Dedup Train Only\nZero Test Leakage)"]
    B --> C["EDA & Baseline\n(TF-IDF + LR / SVM)"]
    B --> D["GPU Fine-Tuning\n(Colab/Kaggle T4\n3 Seeds: IndoBERT & DistilBERT)"]
    D --> E["Error Analysis\n(64 Errors, 6 Categories)"]
    D --> F["CPU Optimization\n(PyTorch INT8 & ONNX INT8\n4.15x Speedup, 119.5 MB)"]
    F --> G["FastAPI Service\n(GET /health, POST /predict)"]
    G --> H["Streamlit Web App\n(Single, Batch & CSV Upload)"]
```

---

## 📊 Model Comparison & Benchmarks

> **Methodological Honesty:** Every number below is sourced directly from executed JSON artifacts in [`artifacts/`](artifacts/). All hyperparameter tuning and checkpoint selection used `validation` (`n=1,260`) strictly. The `test` split (`n=500`) was evaluated **once** via [`src/eval_test_once.py`](src/eval_test_once.py) after locking all configurations.

### 1. Core Model Comparison (Validation 3-Seed & CPU Footprint)

| Model | Macro F1 (rata-rata 3 seed) | Simpangan | Latency CPU | Ukuran |
| :--- | :--- | :--- | :--- | :--- |
| **TF-IDF + LR** | `0.8468` *(val)* | N/A (deterministik) | `1.71 ms` (p50) / `2.32 ms` (p95) | `1.28 MB` |
| **DistilBERT multibahasa** | `0.8735` *(val)* | `±0.0020` (`ddof=1`) | — *(pembanding GPU)* | `516.24 MB` |
| **IndoBERT** | `0.9169` *(val; best seed `42`: `0.9273`)* | `±0.0092` (`ddof=1`) | `237.21 ms` (p50) / `473.51 ms` (p95) | `474.74 MB` |
| **IndoBERT int8 / ONNX** | `0.9274` *(`onnx_int8`, Δ `+0.0001` vs FP32)* | N/A *(quantized dari best seed `42`)* | **`57.10 ms`** (p50) / `117.37 ms` (p95) | **`119.52 MB`** |

### 2. Final Locked `test` Evaluation (Executed Once, `n=500`)

| Model (Best Validation Checkpoint) | Test Macro F1 | Test Accuracy | Positive F1 | Neutral F1 | Negative F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **TF-IDF + LR** | `0.7148` | `0.7540` | `0.7486` | `0.5802` | `0.8156` |
| **DistilBERT Multibahasa** *(seed 2025)* | `0.8108` | `0.8500` | `0.8829` | `0.6712` | `0.8784` |
| **IndoBERT (`indobert-base-p1`)** *(seed 42)* | **`0.9000`** | **`0.9240`** | **`0.9398`** | **`0.8075`** | **`0.9528`** |

### 3. CPU Optimization & Quantization Benchmark (`Intel 8-core, 4 threads`)

| IndoBERT Variant | Val Macro F1 | Δ F1 vs FP32 | p50 Latency | p95 Latency | Speedup (p50) | Throughput (`batch=32`) | Disk Size |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch FP32** *(Reference)* | `0.9273` | `+0.0000` | `237.21 ms` | `473.51 ms` | `1.00×` | `4.09 sent/s` | `474.74 MB` |
| **PyTorch Dynamic INT8** | `0.9292` | `+0.0019` | `192.72 ms` | `362.72 ms` | `1.23×` (`-18.8%`) | `5.45 sent/s` | `230.16 MB` |
| **ONNX Runtime FP32** | `0.9273` | `+0.0000` | `118.03 ms` | `250.16 ms` | `2.01×` (`-50.2%`) | `4.89 sent/s` | `475.00 MB` |
| **ONNX Runtime Dynamic INT8** ⭐ | **`0.9274`** | **`+0.0001`** | **`57.10 ms`** | **`117.37 ms`** | **`4.15×` (`-75.9%`)** | **`10.82 sent/s`** | **`119.52 MB`** |

- **Logit Parity Check (PyTorch FP32 vs ONNX FP32, `n=32`):** `max_abs_logit_diff = 2e-06`, `max_abs_prob_diff = 0.0`, `argmax_agreement = 100.0%` (`parity_passed = True`).
- **Default Production Backend:** `onnx_int8` (configurable via `SENTIMENID_MODEL_BACKEND`).

---

## 🔍 Answers to the 3 Core Research Questions

### 1. Seberapa jauh fine-tuning IndoBERT mengalahkan baseline TF-IDF?
- Pada **`validation` (`n=1,260`)**, IndoBERT mencapai **Macro F1 `0.9169 ± 0.0092`** (3 seed), unggul **`+7.01` poin** di atas baseline TF-IDF + Logistic Regression (`0.8468`) dan **`+4.34` poin** di atas DistilBERT Multibahasa (`0.8735 ± 0.0020`).
- Keunggulan IndoBERT paling drastis terlihat pada **`test` (`n=500`)** yang mengalami *distribution shift* (kelas `neutral` naik dari `10.4%` → `17.6%`): TF-IDF + LR anjlok ke `0.7148`, sedangkan **IndoBERT bertahan kokoh di `0.9000` (`+18.52` poin Macro F1)**.

### 2. Pola kesalahan apa yang masih muncul pada model terbaik?
Audit penuh terhadap seluruh **64 kesalahan** IndoBERT terbaik (`seed=42`, `validation`, error rate `5.08%`) dalam [reports/error_analysis.md](reports/error_analysis.md):

| Rank | Kategori Kesalahan | Jumlah | Persentase |
| ---: | :--- | ---: | ---: |
| 1 | **Label ambigu atau potensi salah anotasi** | `23` | `35.94%` |
| 2 | **Lainnya (sentimen campuran dalam satu kalimat)** | `14` | `21.88%` |
| 3 | **Negasi** | `10` | `15.62%` |
| 4 | **Bahasa gaul, typo, atau singkatan informal** | `9` | `14.06%` |
| 5 | **Kalimat terlalu pendek / konteks tidak cukup** | `5` | `7.81%` |
| 6 | **Sarkasme / ironi** | `3` | `4.69%` |

> **Key Insight:** Banyak kesalahan ber-confidence tinggi (`>0.99`) ternyata berasal dari **label noise di dataset SmSA** (contoh: ulasan keluhan *"makanan tidak sesuai lidah, harga tidak setimpal"* berlabel `positive`, atau pujian *"ayam dan keju cair cukup enak, luas"* berlabel `negative`) serta ulasan restoran bersentimen campuran (*tempat bagus, tapi pelayanan lama*).

### 3. Bagaimana membuat model cukup ringan untuk inferensi CPU dengan penurunan kualitas minimal?
Mengekspor IndoBERT ke **ONNX Runtime Dynamic INT8 (`onnx_int8`)** memangkas latency CPU per kalimat sebesar **75.9%** (`237.21 ms → 57.10 ms`, **4.15× lebih cepat**), meningkatkan throughput batch-32 sebesar **2.65×**, dan mengecilkan ukuran file di disk sebesar **74.8%** (`474.74 MB → 119.52 MB`) dengan **0 penurunan Macro F1** (`0.9273 → 0.9274`).

---

## 📈 Visual Insights

<details>
<summary><b>Klik untuk melihat grafik EDA & Confusion Matrix IndoBERT</b></summary>

#### IndoBERT Validation Confusion Matrix (Best Seed 42, Macro F1 = 0.9273)
![IndoBERT Validation Confusion Matrix](reports/figures/cm_indobert_val.png)

#### Token Length Distribution (Native IndoBERT & DistilBERT Tokenizers — `<0.2%` truncated at `128`)
![Token Length Distribution](reports/figures/token_length_distribution.png)

#### Class Distribution Across Splits (Highlighting `train/val` vs `test` Shift)
![Class Distribution](reports/figures/class_distribution.png)

</details>

---

## 🌐 Web App & REST API Demo

Proyek ini **sudah dilengkapi aplikasi web interaktif dan REST API siap pakai** untuk langsung menguji sentimen kalimat bahasa Indonesia secara real-time di CPU:

### 1. Streamlit Web App ([`app/streamlit_app.py`](app/streamlit_app.py))
- **Prediksi Tunggal:** Ketik ulasan langsung atau klik **6 tombol contoh siap pakai** (*Positif Jelas, Negatif Jelas, Netral, Negasi, Sarkasme, Bahasa Gaul*) + visualisasi bar chart probabilitas per kelas.
- **Prediksi Batch & CSV:** Analisis banyak kalimat sekaligus atau unggah file `.csv` (kolom `text`) dan unduh hasil prediksi sebagai CSV.
- **Live Telemetry:** Menampilkan status API, backend aktif (`onnx_int8`), nama model, dan latency per request (ms).

### 2. FastAPI REST Service ([`app/main.py`](app/main.py))
Dilengkapi dokumentasi Swagger interaktif otomatis di `http://127.0.0.1:8000/docs`, validasi Pydantic v2 (menolak input kosong/whitespace dan batas batch >32 dengan HTTP `422`), dan *lifespan model loading* (model dimuat sekali saat startup).

**Contoh Request (`POST /predict`):**
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Makanannya enak banget dan pelayanannya ramah!", "Kecewa berat, mahal tapi rasanya tidak enak."]}'
```

**Contoh Response Aktual (`onnx_int8` CPU):**
```json
{
  "backend": "onnx_int8",
  "model_name": "indobenchmark/indobert-base-p1",
  "latency_ms": 67.77,
  "count": 2,
  "predictions": [
    {
      "text": "Makanannya enak banget dan pelayanannya ramah!",
      "label": "positive",
      "confidence": 0.999697,
      "scores": { "positive": 0.999697, "neutral": 0.000138, "negative": 0.000164 }
    },
    {
      "text": "Kecewa berat, mahal tapi rasanya tidak enak.",
      "label": "negative",
      "confidence": 0.99943,
      "scores": { "positive": 0.000427, "neutral": 0.000143, "negative": 0.99943 }
    }
  ]
}
```

---

## 🛡️ Data Hygiene & Anti-Leakage Discipline

- **Dataset:** [`indonlp/indonlu`](https://huggingface.co/datasets/indonlp/indonlu) subset `smsa` (lisensi `MIT`), dimuat via branch `refs/convert/parquet` (`76217a3cb208020cb7c02d96489497b5be3e7e11`), dengan adapter fallback `emot` tersedia di [`src/data_prep.py`](src/data_prep.py).
- **Duplicate Audit:** Ditemukan 67 exact duplicate di `train`, 14 exact (16 normalized) overlap `train ↔ validation`, dan **0 overlap** dengan `test`. Kebijakan `dedup_train_and_remove_cross_val` membersihkan 84 baris dari `train` saja (`11,000 → 10,916`), menjaga `validation` (`1,260`) dan `test` (`500`) tetap utuh.
- **No Silent Truncation:** Audit tokenizer asli membuktikan `<0.2%` sampel melebihi 128 token (`0.009%` untuk IndoBERT), memvalidasi `max_length=128`.
- **Transformer-Safe Preprocessing:** Stopword dan kata negasi (`tidak`, `kurang`, `belum`, `bukan`) **tidak dihapus** dan **tidak di-stemming** untuk model transformer.

---

## 📁 Repository Structure

```text
SentimenID/
├── app/
│   ├── main.py                      # FastAPI service (/health, /predict batch & single)
│   ├── schemas.py                   # Pydantic v2 validation schemas
│   └── streamlit_app.py             # Interactive Streamlit Web App (single, batch, CSV)
├── configs/
│   └── experiment.yaml              # Centralized experiment hyperparameters & paths
├── notebooks/
│   ├── train_sentimenid_gpu.ipynb   # Self-contained Colab/Kaggle GPU multi-seed notebook
│   ├── build_gpu_notebook.py        # Notebook generator with AST syntax validation
│   └── NOTEBOOK_GUIDE.md            # Cell-by-cell Indonesian study guide
├── src/
│   ├── config.py                    # YAML config loader
│   ├── data_prep.py                 # HF Parquet loader, license check, duplicate audit
│   ├── eda.py                       # EDA stats, native tokenizer audit, plots
│   ├── baseline.py                  # TF-IDF (1,2)-gram + LR/SVM ablations & CPU bench
│   ├── train_transformer.py         # Multi-seed HF Trainer (fp16/bf16, val selection)
│   ├── evaluate.py                  # Macro F1, multi-seed aggregation (ddof=1), CM plot
│   ├── eval_test_once.py            # Guardrailed one-time final test evaluation
│   ├── error_analysis.py            # 64-error audit across 6 categories + report builder
│   ├── optimize_cpu.py              # PyTorch INT8 & ONNX Runtime export + CPU benchmark
│   ├── inference.py                 # Unified predictor (onnx_int8 / onnx_fp32 / int8 / fp32)
│   └── update_readme_metrics.py     # Sync script from JSON artifacts
├── reports/
│   ├── eda_summary.md               # Full EDA report
│   ├── error_analysis.md            # Full 64-error analysis report & recommendations
│   └── figures/                     # Class distribution, token lengths, confusion matrices
├── artifacts/                       # Verified JSON metrics & error annotation CSVs
├── tests/                           # 21 automated pytest tests (data, training, error, API)
├── requirements.txt                 # Full dependencies (train + serve)
├── requirements-train.txt           # Training & analysis dependencies
├── requirements-serve.txt           # Lightweight CPU serving dependencies
└── .env.example                     # Environment variable configuration template
```

---

## 🚀 Quickstart

### 1. Install Dependencies
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 2. Run the Web App & REST API Locally
Buka **2 terminal** di root folder proyek:

**Terminal 1 — Jalankan FastAPI Backend (`http://127.0.0.1:8000`):**
```powershell
.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Jalankan Streamlit Web App (`http://localhost:8501`):**
```powershell
.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

### 3. Run Automated Tests (`21/21 passing`)
```powershell
.venv\Scripts\python.exe -m pytest -v -p no:huggingface_hub
```

### 4. Reproduce the Full ML Pipeline
```powershell
.venv\Scripts\python.exe -m src.data_prep       # Download SmSA Parquet & duplicate audit
.venv\Scripts\python.exe -m src.eda             # Generate EDA report & plots
.venv\Scripts\python.exe -m src.baseline        # Train & benchmark TF-IDF baseline
# (Run notebooks/train_sentimenid_gpu.ipynb on Colab/Kaggle GPU & extract to artifacts/)
.venv\Scripts\python.exe -m src.error_analysis  # Audit 64 validation misclassifications
.venv\Scripts\python.exe -m src.optimize_cpu    # Export ONNX/INT8 & benchmark CPU
```

---

## 📚 Reports & Learning Guides

- **[Laporan EDA Lengkap](reports/eda_summary.md)** — Distribusi kelas, audit duplikat intra/cross-split, audit panjang token asli, dan fenomena bahasa Indonesia.
- **[Laporan Error Analysis (64 Kasus)](reports/error_analysis.md)** — Confusion matrix, distribusi 6 kategori kesalahan, contoh kalimat nyata, dan rekomendasi perbaikan.
- **[Panduan Belajar Notebook GPU](notebooks/NOTEBOOK_GUIDE.md)** — Penjelasan baris-per-baris setiap sel di `train_sentimenid_gpu.ipynb`.

---

## ⚠️ Limitations & Future Work

- **Dataset Label Noise:** ~36% error IndoBERT di validasi beririsan dengan label ambigu atau indikasi salah anotasi pada IndoNLU SmSA; *Confident Learning* (Cleanlab) dan *label smoothing* dapat dicoba pada iterasi berikutnya.
- **Mixed-Sentiment Reviews:** Klasifikasi 3-kelas tingkat dokumen belum memisahkan aspek berbeda (mis. makanan enak vs pelayanan lambat); pengembangan produksi idealnya beralih ke **Aspect-Based Sentiment Analysis (ABSA)**.
- **Probability Calibration:** Fine-tuned IndoBERT cenderung *overconfident* pada sampel salah (`>0.99`); *Temperature Scaling* pada `validation` direkomendasikan untuk kalibrasi confidence.
- **Planned Stretch Goals:** LoRA (`peft`) efficiency comparison, zero-shot/few-shot LLM cost benchmark, dan LIME/SHAP token-level explainability.

---

## 📝 Resume / CV Bullets (Auto-Grounded in Actual Metrics)

- Fine-tuned IndoBERT for Indonesian sentiment classification, improving macro F1 from **0.8468** (TF-IDF + Logistic Regression) to **0.9169 ± 0.0092** (mean of 3 seeds, validation; **0.9000** vs **0.7148** on final test); categorized **64** misclassifications into **6** error types to guide analysis.
- Reduced CPU inference latency by **75.9%** (`237.2 ms → 57.1 ms` p50) and model size by **74.8%** (`474.7 MB → 119.5 MB`) through ONNX Runtime `int8` dynamic quantization with **0.00** points of F1 loss (`+0.0001`); deployed behind a FastAPI batch endpoint and Streamlit web app backed by 21 `pytest` tests.
