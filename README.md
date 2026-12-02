# Klasifikasi Gaya Belajar & Prediksi IPK — Proyek UAS Pembelajaran Mesin

Proyek UAS mata kuliah **Pembelajaran Mesin**, Universitas Atma Jaya Yogyakarta, Gasal 2026/2027 — **Kelompok KelpLOL**.

| Nama | NPM |
|---|---|
| Andika Surya Wonowijaya | 240712825 |
| Samuel Viva Gracia | 240712828 |
| Rhiquelshen Charolim | 240712846 |

| Proyek | Framework | Fitur X | Target y | Model dibandingkan | Model tersimpan |
|---|---|---|---|---|---|
| A — Klasifikasi | VARK | 64 indikator 0/1 (16 skenario × V/A/R/K) | `label_vark` (Visual / Aural / Read/Write / Kinesthetic / Seri) | SVM vs Random Forest | SVM (RBF) |
| B — Regresi | Felder–Silverman | 32 item Likert 1–5 | `ipk` (numerik 0–4) | Linear Regression vs Random Forest Regressor | Random Forest |

**Aplikasi Streamlit:** [ISI tautan deployment] · **Repository:** [ISI tautan repository]

## Struktur folder

```
├── app.py                         # aplikasi Streamlit (tab Klasifikasi & Regresi)
├── requirements.txt
├── README.md
├── anggota_dan_tautan.txt
├── Laporan_UAS.pdf
├── notebook/
│   ├── Notebook_A_Klasifikasi.ipynb
│   └── Notebook_B_Regresi_IPK.ipynb
├── dataset/
│   ├── KelpLOL_survey_prepared.csv   # input: dataset hasil UTS (tanpa identifier langsung)
│   ├── KelpLOL_data_dictionary.xlsx  # input: data dictionary UTS (teks pertanyaan, kunci VARK)
│   ├── Dataset_klasifikasi.csv       # output: X + label_vark (192 baris)
│   └── Dataset_regresi.csv           # output: X + ipk (173 baris)
├── models/
│   ├── Model_klasifikasi.joblib      # pipeline + metadata (fitur, kelas, teks pertanyaan)
│   └── Model_regresi.joblib
└── figures/                          # grafik EDA & evaluasi (dibuat otomatis oleh notebook)
```

## Cara menjalankan

```bash
pip install -r requirements.txt jupyter

# 1. Latih ulang dan buat ulang dataset, model, serta grafik
cd notebook
jupyter nbconvert --to notebook --execute --inplace Notebook_A_Klasifikasi.ipynb
jupyter nbconvert --to notebook --execute --inplace Notebook_B_Regresi_IPK.ipynb
cd ..

# 2. Jalankan aplikasi
streamlit run app.py
```

Notebook juga bisa dibuka di Jupyter lalu dijalankan dengan *Restart & Run All*. Hasil dapat direproduksi (`random_state = 42`). Gunakan **scikit-learn 1.9.1** sesuai `requirements.txt`, karena file `.joblib` bergantung pada versi scikit-learn.

**Deploy ke Streamlit Community Cloud:** push repository ke GitHub → share.streamlit.io → *New app* → pilih repository, branch `main`, file `app.py` → pada *Advanced settings* pilih Python 3.13 → *Deploy*.

## Ringkasan metode

- Data berasal dari survei resmi dosen dan diproses pada UTS (194 → 192 respons). Data mentah **tidak** disertakan di repository.
- Split train:test **80:20, `random_state = 42`** (stratifikasi untuk klasifikasi), dilakukan sebelum scaling/imputasi/tuning. Preprocessing berada di dalam `Pipeline`, sehingga hanya dipelajari dari data training.
- Hyperparameter dipilih dengan GridSearchCV 5-fold **pada data training**. Model akhir dipilih dari skor cross-validation, bukan skor test.
- Regresi: 19 responden tanpa IPK (mahasiswa tanpa riwayat IPS) **dikeluarkan, tidak diimputasi**.

## Hasil

**Klasifikasi (test, n = 39)**

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Baseline mayoritas | 0,256 | 0,082 |
| SVM | 0,641 | 0,614 |
| Random Forest | 0,641 | 0,612 |

Kesalahan hampir seluruhnya terjadi pada responden yang skornya seri atau unggul 1 poin; kelas `Seri` paling sulit.

**Regresi IPK (test, n = 35)**

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline rerata | 0,356 | 0,442 | −0,001 |
| Linear Regression | 0,416 | 0,524 | −0,410 |
| Random Forest | 0,365 | 0,445 | −0,017 |

Jawaban Felder–Silverman praktis tidak memprediksi IPK (setara baseline). Ini konsisten dengan EDA dan temuan UTS.

## Batas interpretasi

- Label klasifikasi dihitung dari jawaban yang juga menjadi fitur; model **meniru aturan skoring**, bukan memvalidasi gaya belajar.
- Prediksi IPK **bukan IPK resmi**, bukan bukti sebab-akibat, dan bukan prediksi prospektif.
- Aplikasi tidak meminta identitas pengguna. Data pribadi tidak dipublikasikan.
