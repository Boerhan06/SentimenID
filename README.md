# SentimenID — Klasifikasi Sentimen Bahasa Indonesia End-to-End

Proyek portofolio ML/NLP end-to-end untuk klasifikasi sentimen ulasan bahasa Indonesia (`positive`, `neutral`, `negative`) berbasis benchmark **IndoNLU SmSA** dengan disiplin metodologi anti-data-leakage, evaluasi multi-seed, analisis error sistematis, optimasi inferensi CPU (`int8` / ONNX Runtime), serta serving via FastAPI & Streamlit.

## 3 Pertanyaan Utama Proyek

1. **Seberapa jauh fine-tuning IndoBERT mengalahkan baseline TF-IDF?**
   - *Baseline TF-IDF + Logistic Regression (`validation`)* sudah terekam di **Macro F1 = 0.8468** (Linear SVM pembanding: **0.8601**). Hasil multi-seed IndoBERT & DistilBERT Multibahasa: `[menunggu hasil run Colab/Kaggle]`.
2. **Pola kesalahan apa yang masih muncul pada model terbaik?**
   - `[menunggu hasil Tahap 3 Error Analysis setelah model IndoBERT selesai dilatih]`
3. **Bagaimana membuat model tersebut cukup ringan untuk inferensi CPU dengan penurunan kualitas yang minimal?**
   - `[menunggu hasil Tahap 4 Dynamic Quantization int8 & ONNX Runtime CPU Benchmark]`

---

## Tabel Perbandingan Model

> **Kebijakan Kejujuran Metrik:** Seluruh angka di bawah berasal langsung dari file JSON hasil eksekusi aktual di `artifacts/`. Angka yang belum dieksekusi di GPU/CPU ditandai dengan placeholder eksplisit. Split `test` belum disentuh selama Tahap 1–2 validasi.

| Model | Macro F1 (rata-rata 3 seed) | Simpangan | Latency CPU | Ukuran |
| :--- | :--- | :--- | :--- | :--- |
| TF-IDF + LR | 0.8468 *(val; test: `[menunggu eval_test_once]`)* | N/A (deterministik) | 1.72 ms (p50) / 3.04 ms (p95) | 1.28 MB |
| DistilBERT multibahasa | `[menunggu hasil run Colab/Kaggle]` | `[menunggu hasil run Colab/Kaggle]` | `[menunggu hasil Tahap 4]` | `[menunggu hasil Tahap 4]` |
| IndoBERT | `[menunggu hasil run Colab/Kaggle]` | `[menunggu hasil run Colab/Kaggle]` | `[menunggu hasil Tahap 4]` | `[menunggu hasil Tahap 4]` |
| IndoBERT int8 / ONNX | `[menunggu hasil Tahap 4]` | `[menunggu hasil Tahap 4]` | `[menunggu hasil Tahap 4]` | `[menunggu hasil Tahap 4]` |

*Catatan: Pada split `validation`, baseline pembanding `TF-IDF + Linear SVM (balanced)` mencapai Macro F1 = **0.8601** (ukuran 1.15 MB). Seluruh metrik baseline tersimpan di [artifacts/metrics_baseline.json](artifacts/metrics_baseline.json).*

---

## Ringkasan Dataset & Temuan EDA (Tahap 1)

Detail lengkap & grafik tersedia di [reports/eda_summary.md](reports/eda_summary.md).

- **Dataset:** `indonlp/indonlu` subset `smsa` (lisensi: `MIT`), dimuat dari branch `refs/convert/parquet` (commit Parquet `76217a3cb208020cb7c02d96489497b5be3e7e11`). Adapter fallback untuk `emot` tersedia di [src/data_prep.py](src/data_prep.py).
- **Pemetaan Label:** `0 = positive`, `1 = neutral`, `2 = negative`.
- **Jumlah Sampel Raw:** `train = 11.000`, `validation = 1.260`, `test = 500`.
- **Audit Duplikat & Anti-Leakage:**
  - `train` intra-split memiliki **67 exact duplicates** (0.609%) dan **70 normalized duplicates** (1 konflik label normalized).
  - Cross-split: **14 exact overlap (16 normalized overlap)** antara `train` dan `validation`; **0 overlap** dengan `test` (`train` vs `test` = 0, `validation` vs `test` = 0).
  - Kebijakan `dedup_train_and_remove_cross_val` menghapus 84 baris dari `train` (`11.000 → 10.916`) sambil menjaga `validation` (`1.260`) dan `test` (`500`) tetap utuh.
- **Imbalance & Distribution Shift:** `train`/`validation` didominasi kelas `positive` (~58.3%) dan minoritas `neutral` (~10.4%, rasio ~5.6x), sedangkan `test` lebih seimbang (`41.6% positive`, `17.6% neutral`, `40.8% negative`, rasio 2.36x). Oleh karena itu **Macro F1** digunakan sebagai metrik utama.
- **Audit Truncation Tokenizer Asli:**
  - `indobenchmark/indobert-base-p1`: `>128` token hanya **0.009%** (`train`) dan **0.0%** (`validation` & `test`).
  - `distilbert-base-multilingual-cased`: `>128` token **0.145%** (`train`), **0.079%** (`validation`), **0.200%** (`test`).
  - Seluruhnya jauh di bawah ambang 2%, sehingga `max_length=128` aman digunakan tanpa silent truncation.
- **Fenomena Bahasa Indonesia (`train`):** 39.52% kalimat mengandung negasi (`tidak`, `kurang`, `belum`, `gak`, dll.) dan 15.57% mengandung kata gaul/singkatan (`sih`, `deh`, `bikin`, `kok`, `gue`, `kayak`, dll.).

---

## Struktur Repository

```text
SentimenID/
├── configs/
│   └── experiment.yaml              # Konfigurasi terpusat (dataset, seed, hyperparameter, path)
├── data/
│   └── README.md                    # Instruksi reproduksi data (raw/processed parquet di-gitignore)
├── notebooks/
│   ├── train_sentimenid_gpu.ipynb   # Notebook GPU self-contained untuk Google Colab / Kaggle
│   ├── build_gpu_notebook.py        # Generator & AST-validator notebook GPU
│   └── NOTEBOOK_GUIDE.md            # Panduan belajar detail tiap sel & kode notebook
├── src/
│   ├── config.py                    # Loader YAML & resolver path
│   ├── data_prep.py                 # Download Parquet HF, cek lisensi, audit duplikat & dedup
│   ├── eda.py                       # EDA distribusi kelas, panjang token asli, fenomena bahasa
│   ├── baseline.py                  # Ablasi TF-IDF (unigram+bigram) + LR / Linear SVM + benchmark CPU
│   ├── evaluate.py                  # Metrik klasifikasi, agregasi multi-seed (ddof=1), plot CM
│   ├── train_transformer.py         # Script training multi-seed (GPU)
│   └── eval_test_once.py            # Evaluasi test satu kali dengan guardrail konfirmasi
├── artifacts/                       # Metrik JSON/CSV kecil (weights besar di-gitignore)
├── reports/
│   ├── eda_summary.md               # Laporan EDA lengkap
│   └── figures/                     # Plot distribusi kelas, panjang token, confusion matrix
├── tests/                           # Automated tests (pytest)
├── requirements.txt                 # Dependensi lengkap
├── requirements-train.txt           # Dependensi training & analisis
├── requirements-serve.txt           # Dependensi serving ringan (FastAPI + Streamlit)
├── pyproject.toml                   # Konfigurasi proyek & pytest
└── .env.example                     # Template environment variables
```

---

## Status Tahapan Eksekusi

- [x] **Tahap 1 — EDA & Baseline:** Verifikasi dataset & lisensi, audit duplikat, audit token length, ablasi baseline TF-IDF + LR/SVM, benchmark CPU baseline, unit test.
- [ ] **Tahap 2 — Fine-Tuning Transformer (GPU Colab/Kaggle):** Script & notebook siap pakai sudah dibuat dan tervalidasi; menunggu eksekusi 3 seed di GPU Colab/Kaggle.
- [ ] **Tahap 3 — Error Analysis (~50 kasus salah IndoBERT):** Menunggu prediksi dari Tahap 2.
- [ ] **Tahap 4 — Optimasi CPU (PyTorch `int8` & ONNX Runtime + Benchmark):** Menunggu model `indobert_best` dari Tahap 2.
- [ ] **Tahap 5 — Serving (FastAPI + Streamlit), Full Test Suite & Finalisasi Laporan:** Menunggu artifak Tahap 2–4.

---

## Cara Menjalankan

### 1. Setup Lingkungan Lokal (CPU)
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-train.txt
```

### 2. Jalankan Tahap 1 (Data Prep, EDA, Baseline) & Test
```powershell
.venv\Scripts\python.exe -m src.data_prep
.venv\Scripts\python.exe -m src.eda
.venv\Scripts\python.exe -m src.baseline
.venv\Scripts\python.exe -m pytest -v -p no:huggingface_hub
```

### 3. Jalankan Tahap 2 di Google Colab / Kaggle (GPU)
1. Unggah [notebooks/train_sentimenid_gpu.ipynb](notebooks/train_sentimenid_gpu.ipynb) ke Google Colab (aktifkan **T4/L4 GPU**) atau Kaggle (**GPU T4/P100**).
2. Jalankan **Sel 1–8** (`RUN_FINAL_TEST_ONCE = False`) untuk melatih 3 seed `indobenchmark/indobert-base-p1` dan `distilbert-base-multilingual-cased`, lalu tinjau hasil `validation`.
3. Setelah konfigurasi terkunci, ubah `RUN_FINAL_TEST_ONCE = True` di Sel 3, jalankan ulang Sel 3, lalu jalankan **Sel 9** (evaluasi `test` satu kali) dan **Sel 10** (ekspor `sentimenid_gpu_artifacts.zip`).
4. Ekstrak hasil ZIP ke folder lokal `artifacts/` (dan pindahkan `figures/*.png` ke `reports/figures/`).

Untuk panduan belajar detail baris-per-baris seluruh kode di notebook, baca [notebooks/NOTEBOOK_GUIDE.md](notebooks/NOTEBOOK_GUIDE.md).

---

## Limitasi Saat Ini
- **Domain & Bahasa:** Dataset IndoNLU SmSA berasal dari ulasan dan komentar media sosial/platform Indonesia; performa bisa berbeda pada domain formal khusus (misalnya dokumen hukum/keuangan) atau bahasa daerah kental.
- **Distribution Shift:** Proporsi kelas pada `test` berbeda cukup signifikan dari `train`/`validation` (kelas `neutral` naik dari 10.4% ke 17.6%).
- **Ketergantungan GPU untuk Fine-Tuning:** Mesin lokal tidak memiliki CUDA GPU, sehingga training transformer dipisahkan ke notebook Colab/Kaggle yang reproducible.

---

## Template Bullet CV (Diisi Otomatis dari Hasil Aktual)

- Fine-tuned IndoBERT for Indonesian sentiment classification, improving macro F1 from `[A: 0.8468 val / menunggu test baseline]` (TF-IDF + Logistic Regression) to `[B: menunggu hasil run Colab/Kaggle]` (mean of 3 seeds); categorized `[N: menunggu Tahap 3]` misclassifications into `[K: 6]` error types to guide analysis.
- Reduced CPU inference latency by `[X: menunggu Tahap 4]`% through int8 dynamic quantization / ONNX Runtime with only `[Y: menunggu Tahap 4]` points of F1 loss; deployed behind a FastAPI batch endpoint.
