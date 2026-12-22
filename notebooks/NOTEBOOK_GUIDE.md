# Panduan Belajar Detail: `notebooks/train_sentimenid_gpu.ipynb`

Dokumen ini menjelaskan **setiap sel dan konsep penting** di dalam [train_sentimenid_gpu.ipynb](train_sentimenid_gpu.ipynb) agar kamu memahami tidak hanya *cara menjalankannya*, tetapi juga *alasan teknis dan metodologis* di balik setiap blok kode.

---

## Gambaran Besar Alur Notebook

```text
[Sel 1] Deteksi Colab/Kaggle + Cek GPU + Folder Output
   ↓
[Sel 2] Install Library (datasets, transformers, accelerate, dll.)
   ↓
[Sel 3] Kunci Konfigurasi (model, hyperparameter, 3 seed, guardrail test)
   ↓
[Sel 4] Load Dataset SmSA (Parquet) + Deduplikasi Train + Pembersihan Minimal
   ↓
[Sel 5] Definisi Fungsi Evaluasi, Seeding, Plot CM, dan Loop Training Multi-Seed
   ↓
[Sel 6] Training 3 Seed IndoBERT  ──► simpan metrics_indobert.json & model terbaik
[Sel 7] Training 3 Seed DistilBERT ─► simpan metrics_distilbert_multi.json & model terbaik
   ↓
[Sel 8] Tabel Perbandingan Validation (3 Seed: Mean ± Std)
   ↓  (Hanya setelah kamu yakin konfigurasi terkunci!)
[Sel 9] Evaluasi Final Split `test` SATU KALI (RUN_FINAL_TEST_ONCE = True)
   ↓
[Sel 10] Bersihkan Checkpoint Sementara & Kemas Semua Hasil ke ZIP
```

---

## Penjelasan Detail Tiap Sel

### Sel 1 — Deteksi Lingkungan (Colab / Kaggle), GPU Check & Output Directory

```python
IN_COLAB = "google.colab" in sys.modules or "COLAB_GPU" in os.environ
IN_KAGGLE = Path("/kaggle/working").exists()
```
- **Apa fungsinya?** Notebook ini dirancang agar bisa jalan di **Google Colab** maupun **Kaggle** tanpa perlu kamu ubah path secara manual.
- **Kenapa mount Google Drive (`USE_GOOGLE_DRIVE = True`)?** Runtime Colab gratis bisa terputus (*disconnect*) setelah beberapa jam atau jika idle. Dengan menyimpan hasil ke `/content/drive/MyDrive/SentimenID_artifacts`, checkpoint dan metrik yang sudah selesai tidak hilang.
- **Cek GPU & `bf16`:**
  ```python
  assert torch.cuda.is_available(), "GPU CUDA tidak terdeteksi!..."
  SUPPORTS_BF16 = bool(torch.cuda.is_bf16_supported())
  ```
  - `assert torch.cuda.is_available()` mencegah kamu tidak sengaja menjalankan fine-tuning transformer di CPU (yang bisa makan waktu berjam-jam).
  - `bf16` (BFloat16) didukung GPU modern seperti L4/A100 dan lebih stabil secara numerik daripada `fp16`. Jika kamu mendapat GPU T4 (yang tidak mendukung `bf16`), kode otomatis memakai `fp16`!

---

### Sel 2 — Instalasi Dependensi

```python
PKGS = ["datasets>=3.0.0", "huggingface-hub>=0.25.0", "transformers>=4.45.0", ...]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PKGS])
```
- **Apa fungsinya?** Memastikan environment Colab/Kaggle punya versi `datasets`, `huggingface-hub`, `transformers`, dan `accelerate` yang konsisten.
- **Kenapa `sys.executable -m pip`?** Lebih aman daripada `!pip` karena selalu memasang ke interpreter Python yang persis sama dengan kernel notebook yang aktif.
- Di akhir sel, semua versi (`torch`, `transformers`, `datasets`, `sklearn`) dicetak untuk keperluan **reproducibility**.

---

### Sel 3 — Konfigurasi Eksperimen (`CONFIG` & Guardrail `RUN_FINAL_TEST_ONCE`)

```python
CONFIG = {
    "dataset_repo": "indonlp/indonlu",
    "dataset_subset": "smsa",
    "dataset_revision": "refs/convert/parquet",
    "seeds": [42, 123, 2025],
    "std_ddof": 1,
    "models": { ... }
}
RUN_FINAL_TEST_ONCE = False
```
- **Kenapa 3 seed (`[42, 123, 2025]`)?** Fine-tuning transformer bersifat stokastik (urutan shuffle data, inisialisasi acak head klasifikasi, dropout). Melaporkan hasil dari 1 seed saja bisa menipu (kebetulan bagus atau jelek). Dengan 3 seed kita bisa melaporkan **rata-rata ± simpangan baku (`ddof=1`, sample std)**.
- **Kenapa `max_length: 128`?** Bukan tebakan! Dari audit EDA Tahap 1, >99.8% kalimat SmSA memiliki panjang ≤128 token pada tokenizer IndoBERT maupun DistilBERT Multibahasa.
- **Kenapa learning rate IndoBERT (`2e-5`) sedikit lebih kecil dari DistilBERT (`3e-5`)?** Model BERT-base (12 layer) cenderung lebih sensitif terhadap LR besar dibanding DistilBERT (6 layer) yang lebih dangkal.
- **Apa itu `warmup_ratio: 0.10` & `weight_decay: 0.01`?**
  - *Warmup 10%*: menaikkan learning rate secara linear dari 0 ke target LR selama 10% langkah pertama agar bobot pretrained tidak "kaget" oleh gradien besar dari classification head yang masih acak.
  - *Weight decay 0.01*: regularisasi L2 pada AdamW untuk mencegah overfitting.
- **Kenapa `RUN_FINAL_TEST_ONCE = False`?** Ini adalah *safety switch* anti-data-leakage agar split `test` tidak ikut tereksekusi berkali-kali saat kamu masih mengecek hasil validasi.

---

### Sel 4 — Load Dataset SmSA (Parquet) & Hygiene Deduplikasi

```python
data_files = {
    split: f"hf://datasets/{repo}@{rev}/{sub}/{split}/*.parquet"
    for split in ("train", "validation", "test")
}
raw_ds = load_dataset("parquet", data_files=data_files)
```
- **Kenapa `refs/convert/parquet`?** Repo `indonlp/indonlu` di branch `main` masih memakai loading script lama (`indonlu.py`) yang tidak lagi didukung `datasets>=3.0/5.0`. Branch otomatis `refs/convert/parquet` dari Hugging Face berisi file Parquet murni yang cepat dan aman.

```python
def minimal_clean_transformer(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()
```
- **Kenapa TIDAK menghapus stopword dan TIDAK melakukan stemming?**
  - Pada TF-IDF (bag-of-words), kata umum kadang jadi noise. Namun pada **Transformer (BERT)**, konteks urutan kata dan kata fungsi seperti *"tidak"*, *"kurang"*, *"belum"*, *"tetapi"*, *"sangat"* justru **kunci utama menentukan sentimen**! Menghapus stopword bisa membalik kalimat *"tidak enak"* menjadi *"enak"*.

```python
# Deduplikasi train saja; validation & test utuh!
df_tr = df_tr[~df_tr["text"].isin(conflict_texts)].drop_duplicates(subset=["text"], keep="first")
val_norms = set(dfs["validation"]["text_norm"])
df_tr = df_tr[~df_tr["text_norm"].isin(val_norms)].reset_index(drop=True)
assert len(dfs["train"]) == 10916 and len(dfs["validation"]) == 1260 and len(dfs["test"]) == 500
```
- **Kenapa `assert` jumlah baris?** Untuk menjamin data di Colab/Kaggle **100% identik** dengan data yang sudah kita audit di laptop lokal (`train=10.916`, `val=1.260`, `test=500`).
- **Kenapa hanya `train` yang dideduplikasi?** Menghapus 67 duplikat intra-train + 17 overlap `train` dengan `validation` menghilangkan kebocoran data (`train → val` leakage), sementara `validation` dan `test` dibiarkan asli agar skor tetap adil dan bisa dibandingkan dengan benchmark IndoNLU resmi.

---

### Sel 5 — Utilitas Evaluasi, Seeding, Plotting & Fungsi Training Multi-Seed

Ini adalah "mesin utama" notebook. Mari bedah tiap fungsinya:

1. **`set_global_seed(seed)`**
   - Mengunci RNG Python (`random`), NumPy (`np.random`), PyTorch CPU (`torch.manual_seed`), dan PyTorch GPU (`torch.cuda.manual_seed_all`) agar setiap seed reproducible.

2. **`softmax_np(logits)`**
   ```python
   shifted = logits - np.max(logits, axis=-1, keepdims=True)
   exp = np.exp(shifted)
   return exp / np.sum(exp, axis=-1, keepdims=True)
   ```
   - Mengubah output mentah model (*logits*) menjadi probabilitas `[0, 1]` yang totalnya 1.
   - Pengurangan `np.max(logits)` adalah trik standar **numerical stability** agar `np.exp(...)` tidak overflow menjadi `inf`/`NaN`.

3. **`compute_metrics_dict(y_true, y_pred)` & `aggregate_runs(runs, ddof=1)`**
   - Menghitung **Macro F1** (rata-rata F1 ketiga kelas dengan bobot setara — krusial karena kelas `neutral` hanya ~10% di train/val!), Weighted F1, Accuracy, per-class F1, dan Confusion Matrix.
   - `ddof=1` menghitung *sample standard deviation* ($\sqrt{\frac{1}{N-1}\sum (x_i - \bar{x})^2}$), konvensi statistik standar untuk sampel kecil ($N=3$ seed).

4. **Deteksi Kompatibilitas API `transformers` v4 vs v5 (`inspect.signature`)**
   ```python
   ta_params = inspect.signature(TrainingArguments.__init__).parameters
   eval_arg_name = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
   ...
   if "warmup_ratio" in ta_params:
       ta_kwargs["warmup_ratio"] = m_cfg["warmup_ratio"]
   else:
       ta_kwargs["warmup_steps"] = m_cfg["warmup_ratio"]
   ```
   - **Kenapa ini penting?** `transformers` versi 4.x dan 5.x memiliki beberapa perbedaan nama argumen (`evaluation_strategy` → `eval_strategy`, `tokenizer` → `processing_class`, `warmup_ratio` → `warmup_steps`). Dengan `inspect.signature`, notebook otomatis menyesuaikan diri terhadap versi `transformers` apa pun yang terpasang di Colab/Kaggle!

5. **Dynamic Padding (`DataCollatorWithPadding`)**
   - Alih-alih memaksa semua kalimat di-pad ke panjang 128 sejak awal (boros komputasi GPU karena rata-rata kalimat hanya ~38 token!), `DataCollatorWithPadding` hanya melakukan padding sepanjang kalimat terpanjang **di dalam masing-masing batch**. Hasilnya: training ~2x lebih cepat dengan hasil matematis identik.

6. **Checkpoint Selection Hanya via `validation macro_f1`**
   ```python
   "load_best_model_at_end": True,
   "metric_for_best_model": "macro_f1",
   "greater_is_better": True,
   ```
   - Di akhir setiap epoch, `Trainer` mengevaluasi `validation`. Setelah 4 epoch selesai, `Trainer` otomatis memuat ulang bobot dari **epoch dengan `validation macro_f1` tertinggi** (bukan epoch terakhir yang mungkin sudah overfit!).

7. **Manajemen Memori GPU & Penyimpanan Checkpoint Seed**
   ```python
   shutil.rmtree(ckpt_tmp, ignore_errors=True)
   del trainer, model
   torch.cuda.empty_cache()
   ```
   - Karena kita melatih 6 model berturut-turut (2 arsitektur × 3 seed), menghapus objek model & memanggil `torch.cuda.empty_cache()` di akhir tiap seed mencegah error **CUDA Out of Memory (OOM)** di GPU T4 15 GB.
   - Checkpoint terbaik dari tiap seed (`models/{model_key}_seed{seed}/`) disimpan sementara agar di Sel 9 kita bisa menghitung **test Macro F1 rata-rata 3 seed ± std**, sementara seed terbaik berdasarkan validasi disalin ke `models/{model_key}_best/`.

---

### Sel 6, Sel 7, dan Sel 8 — Eksekusi Training & Ringkasan Validasi

- **Sel 6:** Menjalankan `run_multi_seed_training("indobert")` untuk 3 seed (`42, 123, 2025`). Di GPU T4 Colab, biasanya memakan waktu ~6–10 menit total untuk 3 seed.
- **Sel 7:** Menjalankan `run_multi_seed_training("distilbert_multi")` untuk 3 seed (~4–7 menit di GPU T4 karena DistilBERT hanya 6 layer).
- **Sel 8:** Menampilkan tabel perbandingan `Val Macro F1 (mean)`, `Std (ddof=1)`, `Val Accuracy (mean)`, dan `Best Seed` antara IndoBERT dan DistilBERT Multibahasa.

**Hal yang perlu kamu perhatikan di Sel 8:**
- Apakah IndoBERT mengalahkan baseline TF-IDF + LR (`0.8468`) dan TF-IDF + SVM (`0.8601`) secara signifikan?
- Seberapa besar `Std (ddof=1)` antar seed? (Jika kecil, misal `< 0.01`, artinya training stabil.)
- Berapa gap antara IndoBERT (khusus bahasa Indonesia) vs DistilBERT Multibahasa (ringan tapi multibahasa)?

---

### Sel 9 — Evaluasi Final Split `test` (Gated One-Time Evaluation)

```python
if not RUN_FINAL_TEST_ONCE:
    print("Test evaluation SKIPPED ...")
else:
    ...
```
- **Kenapa dipisah dan dikunci?** Dalam riset ML yang jujur, split `test` hanya boleh dipakai **satu kali** setelah semua keputusan model/hyperparameter selesai. Jika kamu melihat skor `test` lalu mengubah learning rate/epoch agar skor `test` naik, maka skor `test` tidak lagi objektif (*test set overfitting*).
- Saat `RUN_FINAL_TEST_ONCE = True`, sel ini:
  1. Memuat ketiga checkpoint seed (`42, 123, 2025`) yang sebelumnya dipilih murni dari `validation`.
  2. Menjalankan inferensi `torch.no_grad()` pada 500 kalimat `test` untuk masing-masing seed.
  3. Menghitung **Test Macro F1 `mean ± std (ddof=1)`** dan menyimpannya ke `metrics_test_transformers.json`.
  4. Menyimpan prediksi detail (teks, label asli, prediksi, confidence, probabilitas tiap kelas) dari seed terbaik ke `predictions_test_indobert_best.csv` — file inilah yang nanti dipakai untuk **Tahap 3 Error Analysis (~50 kasus salah)**!

---

### Sel 10 — Pembersihan & Pengemasan ke `sentimenid_gpu_artifacts.zip`

- Menghapus folder `*_seed{42,123,2025}` yang besar (~400 MB per seed) dan **hanya mempertahankan `models/indobert_best/` serta `models/distilbert_multi_best/`** bersama semua JSON metrik, CSV prediksi, dan gambar confusion matrix.
- Mengemas semuanya ke satu file `sentimenid_gpu_artifacts.zip` agar mudah diunduh ke laptop lokal lalu diproses oleh script Tahap 3 (Error Analysis), Tahap 4 (Quantization `int8` & ONNX Runtime CPU Benchmark), dan Tahap 5 (FastAPI + Streamlit).

---

## Ringkasan Konsep ML Engineering yang Kamu Pelajari di Notebook Ini
1. **Anti-Data-Leakage:** Deduplikasi `train` terhadap `val`, pemilihan checkpoint hanya via `validation`, dan evaluasi `test` terpisah sekali jalan.
2. **Multi-Seed Evaluation:** Melaporkan `mean ± std (ddof=1)` dari minimal 3 seed untuk membuktikan hasil bukan kebetulan.
3. **Preprocessing yang Tepat per Arsitektur:** Agresif untuk TF-IDF, minimal (pertahankan negasi & stopword) untuk Transformer.
4. **Efisiensi GPU:** Dynamic padding (`DataCollatorWithPadding`), mixed precision otomatis (`bf16`/`fp16`), dan cleanup memori VRAM antar seed.
5. **Defensive Engineering:** Deteksi environment Colab/Kaggle otomatis, checkpointing ke Drive, dan inspeksi API `transformers` agar tahan perubahan versi library.
