# Laporan EDA — SentimenID (IndoNLU SmSA)

## 1. Metadata & Verifikasi Dataset
- **Dataset ID:** `indonlp/indonlu` (subset: `smsa` — Indonesian Sentiment Analysis (SmSA))
- **Revision / Format:** `refs/convert/parquet` (Parquet commit: `76217a3cb208020cb7c02d96489497b5be3e7e11`; Main commit: `939bfb4e87cd0f4f717f4222ec19c55cdc302982`)
- **Lisensi (Hugging Face Card):** `['mit']`
- **Waktu Unduh (UTC):** `2026-12-21T19:13:16.002732+00:00`
- **Pemetaan Label (`id2label`):** `{'0': 'positive', '1': 'neutral', '2': 'negative'}`
- **Jumlah Sampel Raw:** train = **11000**, validation = **1260**, test = **500**

## 2. Distribusi Kelas & Imbalance

| Split | Total | Positive | Neutral | Negative | Imbalance Ratio (max/min) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train` | 11000 | 6416 (58.33%) | 1148 (10.44%) | 3436 (31.24%) | 5.589x |
| `validation` | 1260 | 735 (58.33%) | 131 (10.4%) | 394 (31.27%) | 5.611x |
| `test` | 500 | 208 (41.6%) | 88 (17.6%) | 204 (40.8%) | 2.364x |

![Class Distribution](figures/class_distribution.png)

## 3. Distribusi Panjang Teks & Audit Truncation Tokenizer

### Panjang Karakter & Kata
| Split | Char Mean | Char Median | Char P95 | Char Max | Word Mean | Word P95 | Word Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 188.9 | 160.0 | 413.0 | 567 | 32.93 | 71.0 | 110 |
| `validation` | 186.12 | 156.0 | 405.0 | 554 | 32.52 | 71.0 | 100 |
| `test` | 142.07 | 123.0 | 295.0 | 477 | 24.93 | 52.0 | 90 |

### Panjang Token (Tokenizer Asli Model)
| Model Tokenizer | Split | Mean | Median | P95 | P99 | Max | >128 Token | >256 Token |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `indobenchmark/indobert-base-p1` | `train` | 37.78 | 33.0 | 79.0 | 89.0 | 132 | 1 (0.009%) | 0 (0.0%) |
| `indobenchmark/indobert-base-p1` | `validation` | 37.45 | 32.0 | 79.0 | 87.0 | 104 | 0 (0.0%) | 0 (0.0%) |
| `indobenchmark/indobert-base-p1` | `test` | 29.07 | 26.0 | 58.0 | 68.04 | 111 | 0 (0.0%) | 0 (0.0%) |
| `distilbert-base-multilingual-cased` | `train` | 49.98 | 44.0 | 104.0 | 116.0 | 176 | 16 (0.145%) | 0 (0.0%) |
| `distilbert-base-multilingual-cased` | `validation` | 49.38 | 43.0 | 104.0 | 113.0 | 131 | 1 (0.079%) | 0 (0.0%) |
| `distilbert-base-multilingual-cased` | `test` | 39.35 | 35.5 | 80.0 | 97.01 | 134 | 1 (0.2%) | 0 (0.0%) |

> **Keputusan `max_length`:** Persentase sampel yang melebihi `128` token berada di bawah **2.0%** pada seluruh split dan kedua tokenizer, sehingga `max_length=128` aman digunakan sebagai default (dengan tetap mendokumentasikan persentase aktual di atas).

![Token Length Distribution](figures/token_length_distribution.png)

## 4. Audit Duplikat (Intra-Split & Cross-Split) + Konflik Label

### Intra-Split
| Split | Total | Empty | Exact Dup Rows | Exact Conflict Texts | Norm Dup Rows | Norm Conflict Texts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 11000 | 0 | 67 (0.609%) | 0 | 70 (0.636%) | 1 |
| `validation` | 1260 | 0 | 0 (0.0%) | 0 | 0 (0.0%) | 0 |
| `test` | 500 | 0 | 0 (0.0%) | 0 | 0 (0.0%) | 0 |

### Cross-Split
| Pair | Exact Overlap (Unique) | Exact Rows in Right | Exact Label Conflicts | Norm Overlap (Unique) | Norm Rows in Right | Norm Label Conflicts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_vs_validation` | 14 | 14 | 0 | 16 | 16 | 0 |
| `train_vs_test` | 0 | 0 | 0 | 0 | 0 | 0 |
| `validation_vs_test` | 0 | 0 | 0 | 0 | 0 | 0 |

**Keputusan Deduplikasi (`dedup_train_and_remove_cross_val`):** Menghapus 84 baris duplikat/konflik di `train` (11000 → 10916 baris). Split `validation` (`modified=False`) dan `test` (`modified=False`) dibiarkan utuh agar angka benchmark tetap jujur dan dapat dibandingkan dengan publikasi IndoNLU.

## 5. Fenomena Kebahasaan Indonesia (Audit pada Split `train`)

| Fenomena | Jumlah Kalimat (`train`) | Persentase |
| :--- | ---: | ---: |
| `has_negation` | 4347 | 39.52% |
| `has_url` | 0 | 0.0% |
| `has_mention` | 0 | 0.0% |
| `has_hashtag` | 0 | 0.0% |
| `has_repeated_chars` | 249 | 2.26% |
| `has_non_ascii_or_emoji` | 0 | 0.0% |
| `has_slang_token` | 1713 | 15.57% |

**Top-20 Kata Gaul / Singkatan Terdeteksi di `train`:** `sih` (533), `deh` (379), `bikin` (342), `kok` (232), `gue` (162), `kayak` (137), `nih` (133), `lo` (96), `dong` (87), `lu` (85), `aja` (46), `gitu` (38), `haha` (29), `nyesel` (10), `pake` (7), `emang` (4), `zonk` (3), `wkwkwk` (3), `udah` (3), `yah` (2)

### Contoh Kalimat dengan Negasi (`train`)
- **[neutral]** mohon ulama lurus dan k212 mmbri hujjah partai apa yang harus diwlh agar suara islam tidak pecah-pecah
- **[negative]** pakai kartu kredit bca tidak untung malah rugi besar
- **[negative]** sifat iri sering muncul pada orang orang yang tidak punya tujuan hidup
- **[negative]** pengalaman bersama indosat hari ini , semoga tidak terjadi pada pelanggan lain . sempat sampai marah-marah dengan pelayanan pelanggan indosat
- **[negative]** hanya mengatasi masalah kayak gini saja anies sandi tidak becus . ke mana saja pasukan kebersihan yang begitu banyak jumlah nya ?

### Contoh Kalimat dengan Bahasa Gaul / Singkatan (`train`)
- **[negative]** (kayak): hanya mengatasi masalah kayak gini saja anies sandi tidak becus . ke mana saja pasukan kebersihan yang begitu banyak jumlah nya ?
- **[negative]** (nih): malu - maluin nih oknum yang tidak bertanggung jawab .
- **[negative]** (lu): suruh ngaca pemain nya ! dasar oneng ! ngomong saja masih ala betawi lu ! kampungan !
- **[negative]** (sih): kafe ini menyajikan sensasi makan dalam gelap . cukup unik sih , tetapi lebih dari sekali , rasanya orang jarang datang lagi . hanya menarik untuk sekadar mencoba .
- **[negative]** (bikin, nih): bikin macet saja nih orang

### Contoh Noise / Karakter Berulang / Non-ASCII (`train`)
- **[neutral]** (repeated_chars): saya sudah registrasi tapi tidak dapat sms dari 5111 .
- **[positive]** (repeated_chars): paling suka sama bagian lemak nya karena lumer di mulut , cuma sayang daging nya agak alot ... bumbu nya khas di banding sate-sate pada umum nya
- **[positive]** (repeated_chars): gerai minuman di foodcourt griya metro , pilihan minuman terbatas minuman botol , kotak , dan air mineral , harga standar food court 3000 - 5000 .
- **[neutral]** (repeated_chars): usung dedi mulyadii , golkar rayu pdip , demokrat dan ppp
- **[positive]** (repeated_chars): pemandangan nya cakeepppp banget . apalagi pas berdiri di atas atap kaca beuuuuuh bikin panas dinginkan dengkul lemes . tapi berkesan banget .
