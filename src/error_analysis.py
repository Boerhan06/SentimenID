"""Systematic Error Analysis for SentimenID (Tahap 3).

Audits all misclassifications of the best IndoBERT model (`indobert_best`, seed 42)
on the `validation` split (n=1,260; 64 misclassifications) — preserving `test` split
integrity against post-hoc leakage.

Exports:
- artifacts/error_analysis_annotations.csv (editable annotation table for all error cases)
- artifacts/error_analysis_summary.json (machine-readable category distribution & CM)
- reports/error_analysis.md (full Indonesian report with CM, distribution, real examples,
  and concrete improvement recommendations)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path

CATEGORIES = [
    "Negasi",
    "Sarkasme / ironi",
    "Bahasa gaul, typo, atau singkatan informal",
    "Label ambigu atau potensi salah anotasi",
    "Kalimat terlalu pendek / konteks tidak cukup",
    "Lainnya (sentimen campuran dalam satu kalimat)",
]

# Curated manual annotations (1-indexed error_id on validation predictions_val_indobert_best.csv)
# Verified directly by reading all 64 misclassified Indonesian reviews/tweets.
CURATED_VAL_ANNOTATIONS: dict[int, tuple[str, str]] = {
    1: ("Lainnya (sentimen campuran dalam satu kalimat)", "Memuji tempat unik/enak di awal, lalu mengeluhkan makanan dan kebersihan kurang (sarang laba-laba, kucing)."),
    2: ("Lainnya (sentimen campuran dalam satu kalimat)", "Memuji PVJ lengkap dan puas di awal, diikuti catatan saran/kekurangan di akhir kalimat."),
    3: ("Bahasa gaul, typo, atau singkatan informal", "Mengandung bahasa daerah Sunda ('sing bisa kudu dibisa', 'nomor hiji') dan gaya kampanye informal."),
    4: ("Label ambigu atau potensi salah anotasi", "Berita duka ('inna lillahi ... meninggal dunia') berlabel netral; bernuansa sedih sehingga model memprediksi negatif."),
    5: ("Lainnya (sentimen campuran dalam satu kalimat)", "Kontras antara deskripsi fasilitas kafe/kolam renang dan keluhan 'sayang sekali hanya seminggu sekali dan mahal'."),
    6: ("Lainnya (sentimen campuran dalam satu kalimat)", "Memuji pemandangan bagus & iga enak banget, lalu mengeluhkan pelayanan lama — sentimen campuran."),
    7: ("Label ambigu atau potensi salah anotasi", "Kalimat mengandung kata emosional kuat ('muak') namun diberi label netral di dataset (potensi salah anotasi)."),
    8: ("Lainnya (sentimen campuran dalam satu kalimat)", "Memuji pemandangan dan tempat enak, tetapi mengkritik keras pelayanan sangat kurang dan lama."),
    9: ("Label ambigu atau potensi salah anotasi", "Kalimat berita/polling politik tentang elektabilitas; kata 'unggul jauh' membuat model memprediksi positif."),
    10: ("Negasi", "Mengandung negasi kontekstual ('rasa standar', 'tidak terlalu ramai') namun keluhan pelayanan agak lama kurang dominan."),
    11: ("Lainnya (sentimen campuran dalam satu kalimat)", "Memuji dekorasi cukup bagus tetapi mengkritik keras tidak adanya area bebas asap rokok untuk anak kecil."),
    12: ("Kalimat terlalu pendek / konteks tidak cukup", "Kalimat status pengiriman singkat ('barang sudah diantar ... rumah lagi kosong') tanpa ekspresi sentimen eksplisit."),
    13: ("Bahasa gaul, typo, atau singkatan informal", "Sangat singkat dengan kata gaul 'mending' dan typo 'mantel' (maksudnya mantap/mantul)."),
    14: ("Label ambigu atau potensi salah anotasi", "Ajakan/kutipan normatif ('mari terus upayakan perubahan ke arah lebih baik') berada di batas tipis antara positif dan netral."),
    15: ("Sarkasme / ironi", "Sindiran/ironi politik ('usaha memukau rakyat ... ini sulap pembangunan, jangan mudah tertipu'); frasa pujian di awal mengecoh model."),
    16: ("Kalimat terlalu pendek / konteks tidak cukup", "Kalimat deskriptif singkat tanpa kata sifat evaluatif eksplisit, sehingga model memprediksi netral."),
    17: ("Negasi", "Mengandung konstruksi negasi halus ('belum mampu bercerita dengan baik') dengan gaya santai ('entah ya', 'gregetan')."),
    18: ("Label ambigu atau potensi salah anotasi", "Teks jelas bernada negatif ('tidak sesuai lidah', 'harga tidak setimpal') tetapi berlabel positif di dataset (indikasi salah anotasi)."),
    19: ("Kalimat terlalu pendek / konteks tidak cukup", "Kalimat sangat pendek (7 kata) tentang figur politik; bias asosiasi entitas membuat model salah prediksi."),
    20: ("Label ambigu atau potensi salah anotasi", "Keluhan eksplisit ('steak disajikan tidak selagi panas, sedikit enek') berlabel positif di dataset — indikasi kuat salah anotasi."),
    21: ("Label ambigu atau potensi salah anotasi", "Gaya headline berita pemerintah ('tingkatkan pertumbuhan ekonomi, pemerintah terus bangun...') yang ambigu antara berita netral dan positif."),
    22: ("Label ambigu atau potensi salah anotasi", "Teks jelas mengeluh ('rasa biasa saja', 'harga overpriced') tetapi berlabel positif di dataset — indikasi kuat salah anotasi."),
    23: ("Bahasa gaul, typo, atau singkatan informal", "Typo/informal ('oh kena kira rasa indomie...') sehingga model menangkap asosiasi positif kata 'selalu dinikmati'."),
    24: ("Sarkasme / ironi", "Kritik retoris/ironis membandingkan bagi-bagi sepeda dengan pertanyaan 'kenapa tidak mau debat dengan mahasiswa?'."),
    25: ("Label ambigu atau potensi salah anotasi", "Pertanyaan kritis bernada skeptis ('mahal mencekik masyarakat') yang berlabel netral; kata emosional menarik prediksi ke negatif."),
    26: ("Label ambigu atau potensi salah anotasi", "Ulasan sangat negatif ('makanan nya gaenak', 'porsi dikit', 'encer banget') namun berlabel netral di dataset (salah anotasi)."),
    27: ("Negasi", "Kalimat kritik dengan negasi ('tidak berkualitas') yang diakhiri klausa faktual ekonomi sehingga arah sentimennya kabur bagi model."),
    28: ("Label ambigu atau potensi salah anotasi", "Awalnya berharap mewah/enak namun 'berubah total' kecewa; berlabel positif di dataset padahal isinya negatif."),
    29: ("Bahasa gaul, typo, atau singkatan informal", "Gaya santai Twitter ('bobok', 'victoryhand', 'sama enak nya') yang bernada positif meski diberi label netral."),
    30: ("Lainnya (sentimen campuran dalam satu kalimat)", "Lima kalimat pujian makanan enak di awal, lalu ditutup satu keluhan 'sayang harga nya mahal sekali'."),
    31: ("Label ambigu atau potensi salah anotasi", "Pernyataan politis ('sengaja dibuat untuk memecahkan nkri') dengan struktur deklaratif seperti berita sehingga diprediksi netral."),
    32: ("Negasi", "Mengandung negasi informal ('kurang klik') + typo ('bateray') dalam kalimat pendek permintaan retur."),
    33: ("Lainnya (sentimen campuran dalam satu kalimat)", "Surat komplain formal yang diawali pujian panjang ('pemandangan indah dan romantis') lalu diikuti kritik staf/manajemen."),
    34: ("Label ambigu atau potensi salah anotasi", "Teks 100% memuji ('cukup enak', 'cukup luas dan open air') tetapi berlabel negatif di dataset (salah anotasi jelas; confidence model 1.000)."),
    35: ("Negasi", "Kalimat informal dengan negasi halus ('sepertinya belum paham deh') yang berlabel netral tapi dibaca model sebagai keluhan negatif."),
    36: ("Label ambigu atau potensi salah anotasi", "Mengeluhkan 'harga tinggi tapi rasa biasa saja', namun berlabel positif di dataset (potensi salah anotasi)."),
    37: ("Label ambigu atau potensi salah anotasi", "Daftar insiden konflik/kriminalitas bernada negatif berat ('digeruduk', 'menyandera') yang diberi label netral (gaya laporan)."),
    38: ("Label ambigu atau potensi salah anotasi", "Berita bisnis netral tentang sponsor Traveloka; kata 'animo masyarakat' mendorong prediksi ke positif."),
    39: ("Sarkasme / ironi", "Kontras sindiran hukum ('pencuri kakap dapat dispensasi, maling kecil langsung...') digabung kalimat berita positif di awal."),
    40: ("Label ambigu atau potensi salah anotasi", "Kalimat motivasi/ucapan positif dari brand ('bersabar dan teruslah berusaha sahabat bni!') yang berlabel netral di dataset."),
    41: ("Negasi", "Kalimat faktual pendek mengandung negasi ('jokowi tidak suka makan nasi'); kata 'tidak suka' memicu prediksi negatif padahal netral."),
    42: ("Lainnya (sentimen campuran dalam satu kalimat)", "Deskripsi netral-positif sejarah warung lomie yang dikombinasikan dengan catatan negatif di akhir ulasan."),
    43: ("Label ambigu atau potensi salah anotasi", "Dominan keluhan ('rasa biasa saja', 'pelayanan sangat lama', 'makanan keluar lama') namun berlabel positif di dataset."),
    44: ("Lainnya (sentimen campuran dalam satu kalimat)", "Cerita rencana menginap gagal karena kamar penuh & macet, berujung pengalaman alternatif — sentimen campuran."),
    45: ("Negasi", "Kalimat kritik bernomor dengan beberapa negasi ('tidak memuaskan', 'tak masalah', 'tidak bisa menempatkan') + typo ('waitig')."),
    46: ("Lainnya (sentimen campuran dalam satu kalimat)", "Menggabungkan syukur ('alhamdulillah', 'dapat diselesaikan') dan keluhan ('sayang nya ada yang mangkrak') dalam satu pesan."),
    47: ("Bahasa gaul, typo, atau singkatan informal", "Diskusi santai pakai bahasa gaul ('feeling gue', 'kayak nya') membahas perbandingan harga GoPay vs taksi."),
    48: ("Negasi", "Sentimen utama masih positif ('masih enak ayam nya'), tapi pengecualian negasi di akhir ('kecuali sambal tidak pedas lagi') membalik prediksi."),
    49: ("Kalimat terlalu pendek / konteks tidak cukup", "Pepatah singkat 6 kata ('kalau ingin sukses harus kerja keras'); ambigu antara netral dan positif."),
    50: ("Negasi", "Permintaan/tuntutan politik dengan negasi ('jangan lupa', 'kalau tidak direvisi') yang berlabel netral tapi bernada menekan."),
    51: ("Bahasa gaul, typo, atau singkatan informal", "Candaan santai/slang internet ('dikangenin', 'bukan pacar : v') yang dibaca netral oleh model."),
    52: ("Lainnya (sentimen campuran dalam satu kalimat)", "Dimulai dengan cerita kesal/negatif ('kesal ... mahal dan rasahya tidak enak') lalu baru mencari seafood enak."),
    53: ("Bahasa gaul, typo, atau singkatan informal", "Kalimat pendek informal ('canggih banget lo'); partikel 'lo' + gaya singkat memicu false negative."),
    54: ("Negasi", "Analisis politik dengan negasi ('tidak ada nya bantahan resmi', 'kerugian', 'wassalam') yang berlabel netral."),
    55: ("Bahasa gaul, typo, atau singkatan informal", "Banyak typo ('portorestoran', 'grill chiaken', 'hageendas') dan gaya cerita deskriptif tanpa kata pujian eksplisit."),
    56: ("Label ambigu atau potensi salah anotasi", "Keluhan jelas ('pilihan ikan kurang banyak', 'kurang sehat') tetapi berlabel positif di dataset — indikasi salah anotasi."),
    57: ("Label ambigu atau potensi salah anotasi", "Kalimat petuah/sapaan brand ('jangan lupa melihat ke bawah ya sahabat bni') berada di batas tipis positif vs netral."),
    58: ("Bahasa gaul, typo, atau singkatan informal", "Ekspresi pujian informal ('keren bangetlah ... mirip kayak manusia'); kata 'bangetlah'/'kayak' mengecoh model."),
    59: ("Lainnya (sentimen campuran dalam satu kalimat)", "Menyebut banyak pilihan makanan tapi mengeluhkan alur antre kasir — terbaca deskriptif/netral."),
    60: ("Lainnya (sentimen campuran dalam satu kalimat)", "Memuji 'lumayan nyaman' namun mengkritik akses lokasi susah dijangkau dan tidak ada kendaraan umum."),
    61: ("Label ambigu atau potensi salah anotasi", "Harapan netral-positif ('rakyat berharap indonesia akan semakin baik') berlabel netral namun bernuansa optimis."),
    62: ("Label ambigu atau potensi salah anotasi", "Keluhan eksplisit ('kurang bumbu', 'lumayan mahal', 'tidak layak') namun berlabel positif di dataset — indikasi salah anotasi."),
    63: ("Kalimat terlalu pendek / konteks tidak cukup", "Kalimat pendek imperatif ('laporkan saja ke polri, kalau tidak ciduk bersama-sama') yang konteksnya terbatas."),
    64: ("Label ambigu atau potensi salah anotasi", "Metafora 'virus kebaikan' dalam doa/harapan; confidence model rendah (0.439) karena kata 'virus' bertabrakan dengan 'kebaikan'."),
}

_NEG_RE = re.compile(r"\b(tidak|tak|bukan|jangan|belum|kurang|gak|ga|nggak|ngga|gk|tdk)\b", re.I)
_SLANG_RE = re.compile(r"\b(gue|gw|lo|lu|bgt|banget|kayak|kyk|mending|deh|nih|sih|gaenak|wkwk)\b", re.I)
_CONTRAST_RE = re.compile(r"\b(tapi|tetapi|namun|sayang|sayangnya|kecuali|padahal)\b", re.I)


def fallback_categorize(row: pd.Series) -> tuple[str, str]:
    text = str(row["text"])
    words = text.split()
    if len(words) <= 9:
        return ("Kalimat terlalu pendek / konteks tidak cukup", "Kalimat sangat pendek (<=9 kata) dengan konteks terbatas.")
    if _CONTRAST_RE.search(text):
        return ("Lainnya (sentimen campuran dalam satu kalimat)", "Mengandung kata kontras (tapi/namun/sayang/padahal) yang mencampur dua polaritas.")
    if _NEG_RE.search(text):
        return ("Negasi", "Mengandung kata negasi yang memengaruhi polaritas kalimat.")
    if _SLANG_RE.search(text):
        return ("Bahasa gaul, typo, atau singkatan informal", "Mengandung ragam bahasa informal/gaul.")
    return ("Label ambigu atau potensi salah anotasi", "Sentimen implisit atau batas kelas ambigu.")


def run_error_analysis(
    config_path: str | Path | None = None,
    split_name: str = "validation",
) -> dict[str, Any]:
    cfg = load_config(config_path)
    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    pred_path = artifacts_dir / f"predictions_{split_name[:3]}_indobert_best.csv"
    if not pred_path.exists():
        pred_path = artifacts_dir / f"predictions_{split_name}_indobert_best.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"Prediction CSV not found for split '{split_name}' in {artifacts_dir}")

    indobert_metrics = json.loads((artifacts_dir / "metrics_indobert.json").read_text(encoding="utf-8"))
    best_seed = indobert_metrics["best_seed"]
    best_seed_run = next(r for r in indobert_metrics["seed_runs"] if r["seed"] == best_seed)

    df = pd.read_csv(pred_path)
    err_df = df[df["label"] != df["pred_label"]].copy().reset_index(drop=True)
    err_df.insert(0, "error_id", range(1, len(err_df) + 1))

    cats: list[str] = []
    rationales: list[str] = []
    for row in err_df.itertuples(index=False):
        eid = int(row.error_id)
        if split_name == "validation" and eid in CURATED_VAL_ANNOTATIONS:
            cat, rat = CURATED_VAL_ANNOTATIONS[eid]
        else:
            cat, rat = fallback_categorize(pd.Series(row._asdict()))
        cats.append(cat)
        rationales.append(rat)

    err_df["error_category"] = cats
    err_df["rationale"] = rationales

    # Export editable CSV & JSON summary
    csv_out = artifacts_dir / "error_analysis_annotations.csv"
    err_df.to_csv(csv_out, index=False)

    total_errors = len(err_df)
    cat_counts = {c: int((err_df["error_category"] == c).sum()) for c in CATEGORIES}
    cat_pcts = {c: round(100.0 * cat_counts[c] / max(total_errors, 1), 2) for c in CATEGORIES}

    # Transition counts (true -> pred)
    transitions = (
        err_df.groupby(["label_name", "pred_label_name"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .to_dict(orient="records")
    )

    summary = {
        "model": "indobenchmark/indobert-base-p1",
        "best_seed": best_seed,
        "split_audited": split_name,
        "test_split_touched": False,
        "total_samples": len(df),
        "total_errors": total_errors,
        "error_rate_pct": round(100.0 * total_errors / max(len(df), 1), 2),
        "macro_f1_best_seed": best_seed_run["macro_f1"],
        "accuracy_best_seed": best_seed_run["accuracy"],
        "confusion_matrix": best_seed_run["confusion_matrix"],
        "label_order": best_seed_run["label_order"],
        "category_counts": cat_counts,
        "category_percentages": cat_pcts,
        "error_transitions": transitions,
    }
    (artifacts_dir / "error_analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Render Markdown report
    md = render_error_analysis_md(summary, err_df)
    (reports_dir / "error_analysis.md").write_text(md, encoding="utf-8")
    return summary


def render_error_analysis_md(summary: dict[str, Any], err_df: pd.DataFrame) -> str:
    cm = np.array(summary["confusion_matrix"])
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    labels = summary["label_order"]

    lines: list[str] = []
    lines.append("# Laporan Error Analysis — SentimenID (IndoBERT Terbaik)")
    lines.append("")
    lines.append("## 1. Ruang Lingkup & Kebijakan Anti-Leakage")
    lines.append(f"- **Model:** `{summary['model']}` (best validation seed = `{summary['best_seed']}`)")
    lines.append(f"- **Split yang Diaudit:** `{summary['split_audited']}` (`n = {summary['total_samples']}` kalimat; split `test` tetap belum disentuh)")
    lines.append(f"- **Performa Model pada Split Ini:** Macro F1 = **{summary['macro_f1_best_seed']:.4f}**, Accuracy = **{summary['accuracy_best_seed']:.4f}**")
    lines.append(f"- **Jumlah Kasus Salah yang Dianalisis:** Seluruh **{summary['total_errors']} prediksi salah** ({summary['error_rate_pct']}% dari `validation`, melebihi target minimal ~50 kasus sehingga bebas bias sampling)")
    lines.append("- **File Anotasi Lengkap:** [artifacts/error_analysis_annotations.csv](../artifacts/error_analysis_annotations.csv)")
    lines.append("")

    lines.append("## 2. Confusion Matrix (Absolut & Persentase Normalisasi per Baris)")
    lines.append("")
    header = "| True \\ Pred | " + " | ".join(labels) + " | Total |"
    sep = "| :--- | " + " | ".join(["---:"] * len(labels)) + " | ---: |"
    lines.append(header)
    lines.append(sep)
    for i, lbl in enumerate(labels):
        row_cells = [f"{cm[i, j]} ({cm_norm[i, j]*100:.1f}%)" for j in range(len(labels))]
        lines.append(f"| **{lbl}** | " + " | ".join(row_cells) + f" | {int(cm[i].sum())} |")
    lines.append("")
    lines.append("![IndoBERT Validation Confusion Matrix](figures/cm_indobert_val.png)")
    lines.append("")

    lines.append("### Pola Transisi Kesalahan Terbanyak")
    for tr in summary["error_transitions"]:
        lines.append(f"- `{tr['label_name']}` → `{tr['pred_label_name']}`: **{tr['count']}** kasus")
    lines.append("")

    lines.append("## 3. Distribusi Kategori Penyebab Kesalahan")
    lines.append("")
    lines.append("| # | Kategori Kesalahan | Jumlah | Persentase |")
    lines.append("| ---: | :--- | ---: | ---: |")
    sorted_cats = sorted(summary["category_counts"].items(), key=lambda kv: kv[1], reverse=True)
    for rank, (cat, cnt) in enumerate(sorted_cats, start=1):
        pct = summary["category_percentages"][cat]
        lines.append(f"| {rank} | **{cat}** | {cnt} | {pct:.2f}% |")
    lines.append(f"| | **Total** | **{summary['total_errors']}** | **100.00%** |")
    lines.append("")

    lines.append("## 4. Contoh Kalimat Nyata per Kategori Kesalahan")
    lines.append("")
    for cat, cnt in sorted_cats:
        pct = summary["category_percentages"][cat]
        lines.append(f"### {cat} ({cnt} kasus / {pct:.1f}%)")
        sub = err_df[err_df["error_category"] == cat].head(3)
        for row in sub.itertuples(index=False):
            txt = str(row.text).replace("\n", " ")
            if len(txt) > 240:
                txt = txt[:237] + "..."
            lines.append(
                f"- **#{row.error_id}** (`true={row.label_name}`, `pred={row.pred_label_name}`, `conf={row.confidence:.3f}`): "
                f"\"{txt}\"  \n  *Penjelasan:* {row.rationale}"
            )
        lines.append("")

    lines.append("## 5. Temuan Utama & Rekomendasi Perbaikan Konkret")
    lines.append("")
    lines.append("1. **Noise Anotasi & Batas Kelas Ambigu (Kategori Terbesar):**")
    lines.append("   - Sejumlah ulasan bernada keluhan eksplisit (mis. #18, #20, #22, #56, #62) berlabel `positive` di SmSA, dan ulasan pujian penuh (#34: *'cukup enak ... cukup luas'*) berlabel `negative`. Ini menandakan **ceiling akurasi praktis** pada SmSA sebagian dibatasi oleh noise label dataset.")
    lines.append("   - *Rekomendasi:* Gunakan **Confident Learning** (mis. Cleanlab) pada split `train` untuk menandai kandidat label noise sebelum retraining, serta pertimbangkan **label smoothing** (`0.05–0.1`) untuk mengurangi overconfidence.")
    lines.append("2. **Sentimen Campuran / Kontras dalam Satu Ulasan:**")
    lines.append("   - Banyak kesalahan `positive ↔ negative` berasal dari ulasan restoran/hotel panjang yang memuji suasana/makanan tetapi mengkritik pelayanan/harga (mengandung *tapi/namun/sayang/kecuali*).")
    lines.append("   - *Rekomendasi:* Di aplikasi produksi nyata, pecah masalah ini menjadi **Aspect-Based Sentiment Analysis (ABSA)** (mis. pisahkan aspek *makanan*, *pelayanan*, *harga*, *tempat*) agar tidak memaksa ulasan campuran ke satu label tunggal.")
    lines.append("3. **Negasi Kontekstual & Overconfidence:**")
    lines.append("   - Kalimat faktual netral dengan kata negasi (*'jokowi tidak suka makan nasi'*) dan pengecualian (*'masih enak ..., kecuali sambal tidak pedas'*) sering diprediksi dengan confidence `>0.99`.")
    lines.append("   - *Rekomendasi:* Terapkan **Temperature Scaling** pada `validation` untuk mengkalibrasi probabilitas (agar kasus ambigu memiliki confidence yang realistis dan bisa diarahkan ke *human review* jika confidence `< 0.70`), plus augmentasi contoh negasi netral vs negatif.")
    lines.append("4. **Bahasa Gaul, Daerah, dan Typo:**")
    lines.append("   - Istilah daerah (*'sing bisa kudu dibisa'*, *'nomor hiji'*) dan typo (*'mantel'*, *'chiaken'*, *'waitig'*) menurunkan pemahaman token.")
    lines.append("   - *Rekomendasi:* Eksperimen dengan model pretrained yang dilatih pada korpus media sosial Indonesia (mis. IndoBERTweet) atau augmentasi typo ringan pada data latih.")
    lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    res = run_error_analysis()
    print(f"Error analysis complete: {res['total_errors']} errors audited on `{res['split_audited']}`.")
    for cat, cnt in sorted(res["category_counts"].items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {cat:48s}: {cnt:2d} ({res['category_percentages'][cat]:5.2f}%)")
