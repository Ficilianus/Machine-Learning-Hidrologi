# Prediksi Debit Harian PDA Citarum-Nanjung (`proyek_v2`)

Pipeline eksperimen *machine learning*, model konseptual hidrologi, ensemble nested, dan evaluasi model fondasi deret waktu (TimesFM 2.5 & 3.0) untuk prediksi debit harian (`h = 1` hari, `m³/s`) di **Pos Duga Air (PDA) Citarum-Nanjung** (`-6,94171° LS, 107,53617° BT`, luas DAS SRTM 30 m `1.746,10 km²`).

> **Peringatan Ilmiah:** Seluruh evaluasi berbasis GPM IMERG Final Run V07B (latensi ~3,5 bulan) merupakan **hindcast** (retrospektif), bukan operasional real-time. **Skenario A** (`18:00 WIB hari t`) adalah prakiraan murni; **Skenario B** (`07:00 WIB hari t+1`) adalah ***nowcast*** karena sepertiga target harian (`Q_07(t+1)`) sudah teramati saat jam terbit.

---

## 1. Struktur Folder

```text
proyek_v2/
├── config.yaml                      # Konfigurasi protokol CV, koordinat pos, & skenario waktu
├── requirements.txt                 # Daftar versi pustaka tepat (Python 3.10.11, CUDA 12.1)
├── README.md                        # Panduan struktur, urutan jalankan, seed, & estimasi waktu
├── docs/
│   ├── Laporan_Akhir_Terpadu_Citarum_Nanjung.md
│   ├── Rancangan_Eksperimen_Subharian_07_12_18.md
│   └── daftar_sumber.md             # Sumber data, versi, lisensi, & tanggal unduh
├── scripts/                         # Skrip unduhan & agregasi geospasial (IMERG V07B, ERA5-Land, DEM)
├── src/
│   ├── data_pipeline.py             # Pipeline anti-kebocoran, 4-fold rolling-origin CV (gap 3 hari)
│   ├── metrics.py                   # NSE, KGE, RMSE, PBIAS, POD/FAR/CSI, block bootstrap 14 hari
│   ├── langkah2_3_blok1_das.py      # Uji kebocoran & Blok 1 berbasis hujan poligon DAS
│   ├── blok2_kompetisi.py           # Kompetisi 22 keluarga model (3.600 trial nested)
│   ├── blok3_loss_puncak.py         # Variasi loss & evaluasi puncak (m = 40)
│   ├── blok5_terbatas.py            # GR4J, HBV residual, & gating 2-rezim
│   ├── revisi_blok3_6_7.py          # Perbaikan Huber, Ensemble 100% nested, & mode kontrafaktual
│   ├── eksperimen_fs4_era5_v2.py    # FS4 ERA5-Land v2 (2x run reprodusibilitas + SHA-256)
│   ├── timesfm/                     # Smoke test, uji batch & kebocoran, T01-T07 zero-shot
│   └── lanjutan/                    # Bagian 5 (Pretrain 1918-2022, Optuna), tfm08/12/13_fix, pembekuan & ekspor naskah
└── results/                         # (Diabaikan Git) registry.csv, pred/, plots/, beku_holdout/, naskah/
```

---

## 2. Konfigurasi Seed & Protokol Validasi
- **Seed utama (model deterministik, bootstrap, Optuna):** `42`
- **Seed neural 5-ulang (Blok 2, Blok 3, FS4 v2, Pembekuan MLP):** `[42, 123, 2024, 777, 999]`
- **Seed neural 3-ulang (Ablasi Pretraining `1918–2022`, Kratzert, DLinear, iTransformer):** `[42, 123, 2024]`
- **Validasi:** 4-fold rolling-origin CV (`2017-10-01` s.d. `2021-09-30`, `gap = 3` hari, `n = 1.441` hari uji, seleksi hiperparameter/scaler/PCA strictly nested pada split kronologis `82/18` + `gap = 3` hari). Seluruh SD antar-fold dilaporkan dengan **`ddof = 1`**.

---

## 3. Urutan Menjalankan & Perkiraan Waktu (`RTX 3050 Ti 4 GB`, Python `3.10.11`)

| Tahap | Perintah | Perkiraan Waktu |
|---|---|---:|
| **0. Persiapan Lingkungan** | `pip install -r proyek_v2/requirements.txt` | ~5 menit |
| **1. Delineasi DAS & Agregasi IMERG V07B (2013–2022)** | `python proyek_v2/scripts/delineasi_das_citarum.py` lalu skrip unduh & agregasi IMERG | ~4–6 jam (unduhan NASA Earthdata) |
| **2. Unduh & Agregasi ERA5-Land v2 (2013–2022 + batas)** | `python proyek_v2/scripts/download_era5_land_citarum.py` + `agregasi_era5_das_v2.py` | ~1–2 jam (antrean CDS) |
| **3. Blok 1 (Poligon DAS & Uji Kebocoran)** | `python proyek_v2/src/langkah2_3_blok1_das.py` | ~3 menit |
| **4. Blok 2 (22 Keluarga Model, 3.600 Trial Nested)** | `python proyek_v2/src/blok2_kompetisi.py` | ~90 menit |
| **5. Blok 3, 5, 6, 7 & Revisi Nested** | `python proyek_v2/src/blok3_loss_puncak.py` → `blok5_terbatas.py` → `revisi_blok3_6_7.py` | ~25 menit |
| **6. FS4 ERA5-Land v2 (2× Run + Hash)** | `python proyek_v2/src/eksperimen_fs4_era5_v2.py` | ~2 menit |
| **7. TimesFM Zero-Shot (`T01–T07`, `batch_size=1`)** | `python proyek_v2/src/timesfm/uji_batch_dan_kebocoran.py` → `run_t01_t03.py` → `run_t04_t07.py` → `evaluasi_t01_t07.py` | ~2,5 jam |
| **8. Jalur Lanjutan (Bagian 5, `tfm12`, `tfm13_fix`, `tfm08`, `EXP_part300`)** | `python proyek_v2/src/lanjutan/run_bagian5_semua.py` → `run_tfm12_tfm13_aman.py` → `run_tfm13_fix.py` → `run_tfm08_dan_gate.py` → `final_ensemble_dan_ringkasan.py` | ~1,5 jam |
| **9. Pembekuan Holdout & Ekspor Tabel/Gambar Naskah** | `python proyek_v2/src/lanjutan/bekukan_model_holdout.py` → `ekspor_tabel_naskah.py` → `buat_gambar_naskah.py` | ~2 menit |
| **10. Blok 8 Holdout `2023–2025` (Hanya Sekali)** | Lihat `proyek_v2/results/beku_holdout/README.md` (menunggu data BBWS) | ~1 menit |
