# Laporan Error Analysis — SentimenID (IndoBERT Terbaik)

## 1. Ruang Lingkup & Kebijakan Anti-Leakage
- **Model:** `indobenchmark/indobert-base-p1` (best validation seed = `42`)
- **Split yang Diaudit:** `validation` (`n = 1260` kalimat; split `test` tetap belum disentuh)
- **Performa Model pada Split Ini:** Macro F1 = **0.9273**, Accuracy = **0.9492**
- **Jumlah Kasus Salah yang Dianalisis:** Seluruh **64 prediksi salah** (5.08% dari `validation`, melebihi target minimal ~50 kasus sehingga bebas bias sampling)
- **File Anotasi Lengkap:** [artifacts/error_analysis_annotations.csv](../artifacts/error_analysis_annotations.csv)

## 2. Confusion Matrix (Absolut & Persentase Normalisasi per Baris)

| True \ Pred | positive | neutral | negative | Total |
| :--- | ---: | ---: | ---: | ---: |
| **positive** | 707 (96.2%) | 9 (1.2%) | 19 (2.6%) | 735 |
| **neutral** | 8 (6.1%) | 111 (84.7%) | 12 (9.2%) | 131 |
| **negative** | 13 (3.3%) | 3 (0.8%) | 378 (95.9%) | 394 |

![IndoBERT Validation Confusion Matrix](figures/cm_indobert_val.png)

### Pola Transisi Kesalahan Terbanyak
- `positive` → `negative`: **19** kasus
- `negative` → `positive`: **13** kasus
- `neutral` → `negative`: **12** kasus
- `positive` → `neutral`: **9** kasus
- `neutral` → `positive`: **8** kasus
- `negative` → `neutral`: **3** kasus

## 3. Distribusi Kategori Penyebab Kesalahan

| # | Kategori Kesalahan | Jumlah | Persentase |
| ---: | :--- | ---: | ---: |
| 1 | **Label ambigu atau potensi salah anotasi** | 23 | 35.94% |
| 2 | **Lainnya (sentimen campuran dalam satu kalimat)** | 14 | 21.88% |
| 3 | **Negasi** | 10 | 15.62% |
| 4 | **Bahasa gaul, typo, atau singkatan informal** | 9 | 14.06% |
| 5 | **Kalimat terlalu pendek / konteks tidak cukup** | 5 | 7.81% |
| 6 | **Sarkasme / ironi** | 3 | 4.69% |
| | **Total** | **64** | **100.00%** |

## 4. Contoh Kalimat Nyata per Kategori Kesalahan

### Label ambigu atau potensi salah anotasi (23 kasus / 35.9%)
- **#4** (`true=neutral`, `pred=negative`, `conf=0.674`): "inna lillahi wa inna ilayhi raji un . kaget sekali mendengar kabar pak nusyirwan wakil walikota samarinda meninggal dunia ."  
  *Penjelasan:* Berita duka ('inna lillahi ... meninggal dunia') berlabel netral; bernuansa sedih sehingga model memprediksi negatif.
- **#7** (`true=neutral`, `pred=negative`, `conf=0.998`): "nih buat yang muak menonton film indonesia di biskop . twitter.com/cinema21/statu"  
  *Penjelasan:* Kalimat mengandung kata emosional kuat ('muak') namun diberi label netral di dataset (potensi salah anotasi).
- **#9** (`true=neutral`, `pred=positive`, `conf=0.989`): "polling pemanasan menuju 2019 backhandindexpointingdown kalau tidak salah polling antara 2013 2014 jokowi selalu berada di posisi puncak dengan unggul jauh dari lawan-lawan nya . nah sekarang jokowi sebagai pertahana menang tipis atas pr..."  
  *Penjelasan:* Kalimat berita/polling politik tentang elektabilitas; kata 'unggul jauh' membuat model memprediksi positif.

### Lainnya (sentimen campuran dalam satu kalimat) (14 kasus / 21.9%)
- **#1** (`true=positive`, `pred=negative`, `conf=0.998`): "untuk kampung daun , tempat unik dan enak buat santai , tapi untuk makanan dan kebersihan sepertinya kurang . karena banyak sarang laba-laba , lalu kucing di mana . __sad__ saya takut kucing . jadi makan juga kurang nyaman ."  
  *Penjelasan:* Memuji tempat unik/enak di awal, lalu mengeluhkan makanan dan kebersihan kurang (sarang laba-laba, kucing).
- **#2** (`true=positive`, `pred=negative`, `conf=0.995`): "pvj adalah salah satu mal tinggi - end dengan penyewa yang cukup lengkap dan beragam . saya cukup puas jika berkunjung ke sini karena cukup banyak pilihan nya . mungkin akan lebih bagus jika ada food court . mal ini menurut saya jelek op..."  
  *Penjelasan:* Memuji PVJ lengkap dan puas di awal, diikuti catatan saran/kekurangan di akhir kalimat.
- **#5** (`true=negative`, `pred=positive`, `conf=0.847`): "swarga loka hanya ada pada hari sabtu , sisa nya hanya kafe di dekat kolam renang , dekat , bukan pinggir . sayang sekali hanya seminggu sekali dan harga nya cukup mahal hanya untuk makanan ringan khas indonesia ."  
  *Penjelasan:* Kontras antara deskripsi fasilitas kafe/kolam renang dan keluhan 'sayang sekali hanya seminggu sekali dan mahal'.

### Negasi (10 kasus / 15.6%)
- **#10** (`true=negative`, `pred=positive`, `conf=0.785`): "saya coba gurame asam manis dan mi goreng , untuk rasa standar , pelayan agak lama padahal kondisi resto tidak terlalu ramai"  
  *Penjelasan:* Mengandung negasi kontekstual ('rasa standar', 'tidak terlalu ramai') namun keluhan pelayanan agak lama kurang dominan.
- **#17** (`true=negative`, `pred=positive`, `conf=0.999`): "entah ya , beberapa film indonesia yang saya tonton sering nya begitu , belum mampu bercerita dengan baik , jadi gregetan ."  
  *Penjelasan:* Mengandung konstruksi negasi halus ('belum mampu bercerita dengan baik') dengan gaya santai ('entah ya', 'gregetan').
- **#27** (`true=negative`, `pred=positive`, `conf=0.991`): "deny itu tidak berkualitas kasar bahasa nya dan dia menutup dari realitas sosial masyarakat bahwa dollar itu sangat berperan besar dalam ekonomi"  
  *Penjelasan:* Kalimat kritik dengan negasi ('tidak berkualitas') yang diakhiri klausa faktual ekonomi sehingga arah sentimennya kabur bagi model.

### Bahasa gaul, typo, atau singkatan informal (9 kasus / 14.1%)
- **#3** (`true=positive`, `pred=negative`, `conf=0.996`): "harus era hukum nya teh mel . sing bisa kudu dibisa kebun . nomor hiji jagoan demokrat untuk jawa barat hiji .... !!!"  
  *Penjelasan:* Mengandung bahasa daerah Sunda ('sing bisa kudu dibisa', 'nomor hiji') dan gaya kampanye informal.
- **#13** (`true=positive`, `pred=neutral`, `conf=0.944`): "mending sariayu acne cara , mantel"  
  *Penjelasan:* Sangat singkat dengan kata gaul 'mending' dan typo 'mantel' (maksudnya mantap/mantul).
- **#23** (`true=neutral`, `pred=positive`, `conf=0.998`): "oh kena kira rasa indomie ayam bawang yang selalu dinikmati didi"  
  *Penjelasan:* Typo/informal ('oh kena kira rasa indomie...') sehingga model menangkap asosiasi positif kata 'selalu dinikmati'.

### Kalimat terlalu pendek / konteks tidak cukup (5 kasus / 7.8%)
- **#12** (`true=neutral`, `pred=negative`, `conf=0.906`): "barang sudah diantar ke rumah , tapi rumah nya lagi kosong"  
  *Penjelasan:* Kalimat status pengiriman singkat ('barang sudah diantar ... rumah lagi kosong') tanpa ekspresi sentimen eksplisit.
- **#16** (`true=positive`, `pred=neutral`, `conf=0.644`): "cuanki ini berbeda dengan cuanki yang biasa dijajakan pedagang keliling . tempat makan ada yang di dalam atau di luar ."  
  *Penjelasan:* Kalimat deskriptif singkat tanpa kata sifat evaluatif eksplisit, sehingga model memprediksi netral.
- **#19** (`true=positive`, `pred=negative`, `conf=0.998`): "bukti jokowi orang nya jauh lebih rendah hati"  
  *Penjelasan:* Kalimat sangat pendek (7 kata) tentang figur politik; bias asosiasi entitas membuat model salah prediksi.

### Sarkasme / ironi (3 kasus / 4.7%)
- **#15** (`true=negative`, `pred=positive`, `conf=0.648`): "infrastruktur dikebut sana - sini adalah usaha jokowi memukau rakyat . nyata nya banyak yang ambruk ! ini sulap pembangunan , jangan mudah tertipu ."  
  *Penjelasan:* Sindiran/ironi politik ('usaha memukau rakyat ... ini sulap pembangunan, jangan mudah tertipu'); frasa pujian di awal mengecoh model.
- **#24** (`true=negative`, `pred=positive`, `conf=0.562`): "pak jokowi suka panggil ibu-ibu , kakek-kakek ke atas panggung atau anak sekolah dasar ditanya lalu diberi sepeda . kenapa tidak mau debat dengan mahasiswa ? suara mahasiswa adalah suara paling jujur dalam sejarah . hadapilah pak presiden ."  
  *Penjelasan:* Kritik retoris/ironis membandingkan bagi-bagi sepeda dengan pertanyaan 'kenapa tidak mau debat dengan mahasiswa?'.
- **#39** (`true=negative`, `pred=positive`, `conf=0.980`): "jokowi minta menteri susi fokus industri pengolahan ikan untuk ekspor jangan lagi mengatakan hukum itu pangalima , karena pencuri kakap dapat dispensasi , tetapi maling kecil langsung diproses . indah nya indonesia"  
  *Penjelasan:* Kontras sindiran hukum ('pencuri kakap dapat dispensasi, maling kecil langsung...') digabung kalimat berita positif di awal.

## 5. Temuan Utama & Rekomendasi Perbaikan Konkret

1. **Noise Anotasi & Batas Kelas Ambigu (Kategori Terbesar):**
   - Sejumlah ulasan bernada keluhan eksplisit (mis. #18, #20, #22, #56, #62) berlabel `positive` di SmSA, dan ulasan pujian penuh (#34: *'cukup enak ... cukup luas'*) berlabel `negative`. Ini menandakan **ceiling akurasi praktis** pada SmSA sebagian dibatasi oleh noise label dataset.
   - *Rekomendasi:* Gunakan **Confident Learning** (mis. Cleanlab) pada split `train` untuk menandai kandidat label noise sebelum retraining, serta pertimbangkan **label smoothing** (`0.05–0.1`) untuk mengurangi overconfidence.
2. **Sentimen Campuran / Kontras dalam Satu Ulasan:**
   - Banyak kesalahan `positive ↔ negative` berasal dari ulasan restoran/hotel panjang yang memuji suasana/makanan tetapi mengkritik pelayanan/harga (mengandung *tapi/namun/sayang/kecuali*).
   - *Rekomendasi:* Di aplikasi produksi nyata, pecah masalah ini menjadi **Aspect-Based Sentiment Analysis (ABSA)** (mis. pisahkan aspek *makanan*, *pelayanan*, *harga*, *tempat*) agar tidak memaksa ulasan campuran ke satu label tunggal.
3. **Negasi Kontekstual & Overconfidence:**
   - Kalimat faktual netral dengan kata negasi (*'jokowi tidak suka makan nasi'*) dan pengecualian (*'masih enak ..., kecuali sambal tidak pedas'*) sering diprediksi dengan confidence `>0.99`.
   - *Rekomendasi:* Terapkan **Temperature Scaling** pada `validation` untuk mengkalibrasi probabilitas (agar kasus ambigu memiliki confidence yang realistis dan bisa diarahkan ke *human review* jika confidence `< 0.70`), plus augmentasi contoh negasi netral vs negatif.
4. **Bahasa Gaul, Daerah, dan Typo:**
   - Istilah daerah (*'sing bisa kudu dibisa'*, *'nomor hiji'*) dan typo (*'mantel'*, *'chiaken'*, *'waitig'*) menurunkan pemahaman token.
   - *Rekomendasi:* Eksperimen dengan model pretrained yang dilatih pada korpus media sosial Indonesia (mis. IndoBERTweet) atau augmentasi typo ringan pada data latih.
