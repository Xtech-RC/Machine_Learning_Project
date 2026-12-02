"""Aplikasi Streamlit UAS Pembelajaran Mesin — Kelompok KelpLOL.

Tab Klasifikasi : prediksi kategori preferensi belajar VARK (model SVM tersimpan).
Tab Regresi     : prediksi IPK dari jawaban Felder–Silverman (model Random Forest tersimpan).

Kedua model dimuat dari file .joblib hasil notebook; aplikasi tidak melatih ulang dan
tidak memakai hasil hard-coded. Encoding input identik dengan notebook.
"""
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_KLF = BASE / "models" / "Model_klasifikasi.joblib"
MODEL_REG = BASE / "models" / "Model_regresi.joblib"

PENJELASAN_VARK = {
    "Visual": "Cenderung paling terbantu oleh representasi visual: diagram, bagan, peta konsep, grafik, dan ilustrasi hubungan.",
    "Aural": "Cenderung paling terbantu oleh penjelasan lisan: mendengarkan, berdiskusi, bertanya, dan menjelaskan secara verbal.",
    "Read/Write": "Cenderung paling terbantu oleh teks tertulis: membaca uraian, membuat catatan, daftar, dan rangkuman.",
    "Kinesthetic": "Cenderung paling terbantu oleh pengalaman langsung: mencoba, praktik, simulasi, dan contoh penerapan nyata.",
    "Seri": "Dua atau lebih modalitas memiliki skor tertinggi yang sama. `Seri` adalah kategori operasional tugas, "
            "bukan gaya belajar tersendiri.",
}
MODAL_NAMA = {"V": "Visual", "A": "Aural", "R": "Read/Write", "K": "Kinesthetic"}

st.set_page_config(page_title="Preferensi Belajar & Prediksi IPK — KelpLOL", page_icon="📘", layout="wide")


@st.cache_resource
def muat_model(path: Path):
    return joblib.load(path)


def cek_versi(paket: dict):
    v = paket.get("sklearn_version")
    if v and v != sklearn.__version__:
        st.warning(f"Model dilatih dengan scikit-learn {v}, sedangkan aplikasi berjalan dengan {sklearn.__version__}. "
                   "Samakan versi sesuai requirements.txt agar hasil konsisten.")


st.title("📘 Preferensi Belajar & Prediksi IPK")
st.caption("Proyek UAS Pembelajaran Mesin — Gasal 2026/2027 — Kelompok KelpLOL. "
           "Aplikasi tidak meminta dan tidak menyimpan identitas pengguna.")

try:
    klf = muat_model(MODEL_KLF)
    reg = muat_model(MODEL_REG)
except FileNotFoundError as e:
    st.error(f"File model tidak ditemukan: {e.filename}. Jalankan kedua notebook terlebih dahulu.")
    st.stop()

tab_klf, tab_reg, tab_info = st.tabs(["🧭 Klasifikasi (VARK)", "🎓 Regresi IPK (Felder–Silverman)", "ℹ️ Tentang"])

# --------------------------------------------------------------------------- Klasifikasi
with tab_klf:
    cek_versi(klf)
    st.subheader(f"Klasifikasi preferensi belajar — framework {klf['framework']}")
    st.write("Untuk setiap situasi, centang **satu atau lebih** pilihan yang paling sesuai dengan diri Anda. "
             "Minimal satu pilihan per situasi.")

    with st.form("form_vark"):
        pilihan = {}
        for i, q in enumerate(klf["skenario"], start=1):
            st.markdown(f"**{i}. {klf['pertanyaan'][q]}**")
            pilihan[q] = {}
            for opt in klf["opsi"][q]:
                pilihan[q][opt["modalitas"]] = st.checkbox(opt["teks"], key=f"{q}_{opt['modalitas']}")
        kirim = st.form_submit_button("Prediksi kategori", type="primary")

    if kirim:
        kosong = [i for i, q in enumerate(klf["skenario"], start=1) if not any(pilihan[q].values())]
        if kosong:
            st.error(f"Situasi nomor {', '.join(map(str, kosong))} belum dijawab. Pilih minimal satu opsi.")
        else:
            # encoding identik dengan notebook: indikator 0/1 vark_qNNN_V/A/R/K
            baris = {f"{q}_{m}": int(pilihan[q].get(m, False)) for q in klf["skenario"] for m in "VARK"}
            X = pd.DataFrame([baris], columns=klf["fitur"])
            kelas = klf["model"].predict(X)[0]

            st.success(f"**Framework:** {klf['framework']}  \n**Kategori prediksi:** {kelas}")
            st.info(PENJELASAN_VARK.get(kelas, ""))

            skor = {MODAL_NAMA[m]: sum(baris[f"{q}_{m}"] for q in klf["skenario"]) for m in "VARK"}
            mx = max(skor.values())
            juara = [k for k, v in skor.items() if v == mx]
            label_aturan = juara[0] if len(juara) == 1 else "Seri"
            with st.expander("Lihat skor modalitas dan perbandingan dengan aturan skoring"):
                st.bar_chart(pd.Series(skor, name="skor"))
                st.write(f"Label menurut aturan skoring panduan: **{label_aturan}**.")
                if label_aturan != kelas:
                    st.write("Prediksi model berbeda dari aturan. Ini biasanya terjadi saat skor tertinggi seri "
                             "atau hanya unggul tipis; lihat analisis kesalahan pada Notebook A.")
            m = klf["metrik_test"]
            st.caption(f"Model: {klf['nama_model']} (accuracy test {m['accuracy']:.2f}, macro-F1 {m['macro_F1']:.2f}). "
                       "Model ini meniru aturan skoring dari jawaban Anda; hasilnya bukan diagnosis dan "
                       "tidak membuktikan keunggulan gaya belajar tertentu.")

# --------------------------------------------------------------------------- Regresi
with tab_reg:
    cek_versi(reg)
    st.subheader(f"Prediksi IPK — framework {reg['framework']}")
    st.warning("⚠️ **Disclaimer:** angka yang dihasilkan adalah **perkiraan model statistik**, **bukan IPK resmi** "
               "dan bukan jaminan atau penilaian akademik. Pada data uji, model ini tidak lebih akurat daripada "
               "menebak rata-rata IPK, sehingga hasil hanya untuk demonstrasi pembelajaran mesin.")
    st.write("Nilai setiap pernyataan: **1** = sangat tidak setuju · **2** = tidak setuju · **3** = netral · "
             "**4** = setuju · **5** = sangat setuju.")

    with st.form("form_fs"):
        jawab = {}
        for i, f in enumerate(reg["fitur"], start=1):
            jawab[f] = st.radio(f"{i}. {reg['pertanyaan'][f]}", options=[1, 2, 3, 4, 5], index=2,
                                horizontal=True, key=f)
        kirim_reg = st.form_submit_button("Prediksi IPK", type="primary")

    if kirim_reg:
        X = pd.DataFrame([jawab], columns=reg["fitur"])   # encoding identik: Likert 1–5 numerik
        ipk = float(reg["model"].predict(X)[0])
        if ipk < 0 or ipk > 4:
            st.error(f"Model menghasilkan nilai {ipk:.2f}, di luar rentang IPK 0–4. Nilai ini tidak bermakna "
                     "sebagai IPK dan ditampilkan apa adanya sebagai peringatan.")
        else:
            st.metric("Perkiraan IPK (skala 0–4)", f"{ipk:.2f}")
        m, b = reg["metrik_test"], reg["metrik_baseline"]
        st.caption(f"Model: {reg['nama_model']}. Pada data uji MAE {m['MAE']:.2f} poin IPK, RMSE {m['RMSE']:.2f}, "
                   f"R² {m['R2']:.2f} (baseline rata-rata: MAE {b['MAE']:.2f}, R² {b['R2']:.2f}). "
                   "Hubungan jawaban survei dengan IPK lemah dan tidak menunjukkan sebab-akibat.")

# --------------------------------------------------------------------------- Info
with tab_info:
    st.markdown(f"""
**Data.** Survei preferensi belajar mahasiswa UAJY (Gasal 2026/2027) yang dibagikan dosen, tanpa data pribadi.

**Klasifikasi.** Fitur: 64 indikator 0/1 dari 16 situasi VARK. Target: kategori VARK hasil aturan skoring panduan
(modalitas dengan skor tertinggi unik; seri → `Seri`). Model tersimpan: **{klf['nama_model']}**.

**Regresi.** Fitur: 32 jawaban Likert Felder–Silverman. Target: IPK numerik. Model tersimpan: **{reg['nama_model']}**.

**Kelompok KelpLOL:** Andika Surya Wonowijaya (240712825), Samuel Viva Gracia (240712828),
Rhiquelshen Charolim (240712846).
""")
