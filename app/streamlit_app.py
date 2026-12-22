"""Streamlit Demo UI for SentimenID connected to the FastAPI backend."""

from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("SENTIMENID_API_URL", "http://127.0.0.1:8000").rstrip("/")

PRESET_EXAMPLES: dict[str, str] = {
    "Positif Jelas": "Makanannya enak banget, tempatnya nyaman, dan pelayanannya ramah serta cepat!",
    "Negatif Jelas": "Kecewa berat, pesanan datang terlambat satu jam dan makanannya sudah dingin.",
    "Netral": "Restoran ini buka setiap hari pukul 10 pagi hingga 10 malam di Jalan Braga Bandung.",
    "Negasi": "Harganya memang tidak murah, tetapi rasanya tidak mengecewakan sama sekali.",
    "Sarkasme": "Wah hebat sekali pelayanannya, cuma nunggu dua jam buat segelas es teh tawar.",
    "Bahasa Gaul": "Bgt sih ini mantul parah, rekomen bgt buat nongkrong bareng temen, ga bakal nyesel!",
}

LABEL_COLORS = {
    "positive": "#16a34a",
    "neutral": "#64748b",
    "negative": "#dc2626",
}


def fetch_health(api_url: str) -> dict | None:
    try:
        r = requests.get(f"{api_url}/health", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def main() -> None:
    st.set_page_config(page_title="SentimenID — Demo Klasifikasi Sentimen", page_icon="🇮🇩", layout="wide")
    st.title("SentimenID — Klasifikasi Sentimen Bahasa Indonesia")
    st.caption("Fine-tuned IndoBERT dengan optimasi CPU (ONNX Runtime / INT8) melalui FastAPI.")

    # Sidebar status
    with st.sidebar:
        st.header("Status Layanan")
        api_url = st.text_input("FastAPI URL", value=API_URL)
        health = fetch_health(api_url)
        if health:
            st.success(f"Online (`{health['status']}`)")
            st.metric("Backend Aktif", health["backend"])
            st.caption(f"Model: `{health['model_name']}`")
            st.caption(f"Versi: `{health['version']}`")
        else:
            st.error("API tidak terjangkau. Jalankan: `uvicorn app.main:app --port 8000`")

    tab_single, tab_batch = st.tabs(["Prediksi Tunggal", "Prediksi Batch (Multi-baris / CSV)"])

    with tab_single:
        st.subheader("Coba Contoh Ulasan Indonesia")
        cols = st.columns(3)
        if "single_input" not in st.session_state:
            st.session_state["single_input"] = PRESET_EXAMPLES["Positif Jelas"]

        for idx, (label_btn, sample_txt) in enumerate(PRESET_EXAMPLES.items()):
            if cols[idx % 3].button(label_btn, use_container_width=True):
                st.session_state["single_input"] = sample_txt

        text_in = st.text_area("Masukkan teks ulasan bahasa Indonesia:", key="single_input", height=110)

        if st.button("Analisis Sentimen", type="primary"):
            if not text_in.strip():
                st.warning("Teks tidak boleh kosong.")
            else:
                try:
                    resp = requests.post(f"{api_url}/predict", json={"text": text_in}, timeout=30)
                    if resp.status_code != 200:
                        st.error(f"Error {resp.status_code}: {resp.text}")
                    else:
                        data = resp.json()
                        pred = data["predictions"][0]
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Prediksi Sentimen", pred["label"].upper())
                        c2.metric("Confidence", f"{pred['confidence']*100:.2f}%")
                        c3.metric("Latency Request", f"{data['latency_ms']:.2f} ms")
                        st.caption(f"Backend aktif: `{data['backend']}` | Model: `{data['model_name']}`")

                        scores_df = pd.DataFrame(
                            {"Sentimen": list(pred["scores"].keys()), "Probabilitas": list(pred["scores"].values())}
                        ).set_index("Sentimen")
                        st.bar_chart(scores_df)
                except Exception as exc:
                    st.error(f"Gagal menghubungi API: {exc}")

    with tab_batch:
        st.subheader("Input Multi-Baris atau Unggah CSV")
        batch_text = st.text_area(
            "Satu ulasan per baris (maks. 32 baris per request):",
            value="\n".join(PRESET_EXAMPLES.values()),
            height=160,
        )
        uploaded = st.file_uploader("Atau unggah file CSV (harus memiliki kolom `text`):", type=["csv"])

        texts_to_run: list[str] = []
        if uploaded is not None:
            df_up = pd.read_csv(uploaded)
            if "text" not in df_up.columns:
                st.error("CSV harus memiliki kolom bernama `text`.")
            else:
                texts_to_run = [str(t).strip() for t in df_up["text"].dropna().tolist() if str(t).strip()]
                st.info(f"Memuat {len(texts_to_run)} teks dari CSV (akan diproses dalam chunk maks. 32).")
        else:
            texts_to_run = [line.strip() for line in batch_text.splitlines() if line.strip()]

        if st.button("Jalankan Prediksi Batch", type="primary"):
            if not texts_to_run:
                st.warning("Tidak ada teks yang valid untuk diprediksi.")
            else:
                all_rows: list[dict] = []
                total_lat = 0.0
                backend_used = ""
                try:
                    for i in range(0, len(texts_to_run), 32):
                        chunk = texts_to_run[i : i + 32]
                        resp = requests.post(f"{api_url}/predict", json={"texts": chunk}, timeout=60)
                        resp.raise_for_status()
                        payload = resp.json()
                        total_lat += payload["latency_ms"]
                        backend_used = payload["backend"]
                        for item in payload["predictions"]:
                            all_rows.append(
                                {
                                    "text": item["text"],
                                    "label": item["label"],
                                    "confidence": item["confidence"],
                                    "prob_positive": item["scores"].get("positive", 0.0),
                                    "prob_neutral": item["scores"].get("neutral", 0.0),
                                    "prob_negative": item["scores"].get("negative", 0.0),
                                }
                            )
                    out_df = pd.DataFrame(all_rows)
                    st.success(
                        f"Selesai memprediksi {len(out_df)} kalimat dalam {total_lat:.2f} ms "
                        f"(backend: `{backend_used}`)."
                    )
                    st.dataframe(out_df, use_container_width=True)
                    st.download_button(
                        "Unduh Hasil CSV",
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="sentimenid_batch_predictions.csv",
                        mime="text/csv",
                    )
                except Exception as exc:
                    st.error(f"Gagal menjalankan prediksi batch: {exc}")


if __name__ == "__main__":
    main()
