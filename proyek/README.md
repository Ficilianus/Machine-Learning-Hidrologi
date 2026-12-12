# Proyek Prediksi Debit Harian Citarum–Nanjung (+1, +2, +3 Hari)

Proyek machine learning hidrologi untuk memprediksi debit rata-rata harian Sungai Citarum di Pos Duga Air Nanjung pada horizon **1, 2, dan 3 hari ke depan** serta mengklasifikasikan status **naik / tidak naik** dibanding hari ini.

> **Catatan Repository**: Melalui `.gitignore`, folder dataset (`dataset/`, `proyek/data/`), hasil eksperimen/model/grafik (`proyek/results/`), dan file laporan (`proyek/docs/`) dikecualikan dari Git sehingga hanya kode sumber dan konfigurasi yang ter-upload ke GitHub.

---

## Struktur Proyek

```text
proyek/
  config.yaml                      # Semua path & parameter (satu sumber kebenaran)
  experiments.yaml                 # Daftar 48 eksperimen terstruktur (E01–E48)
  requirements.txt                 # Dependensi Python
  README.md                        # Panduan & rangkuman kode
  scripts/
    scenario.py                    # Pembungkus CLI untuk skenario "Jika Hujan"
  src/
    __init__.py                    # Penanda paket Python
    data_loader.py                 # Pemuatan, praproses, interpolasi celah, & split kronologis
    features.py                    # Rekayasa fitur hidrologi (F0–F5) & target
    models.py                      # Baseline, pohon keputusan, & jaringan saraf PyTorch
    evaluate.py                    # Metrik hidrologi (NSE, KGE, POD/FAR/CSI) & grafik
    run_experiments.py             # Orkestrasi eksperimen (--dry-run, resume otomatis)
    scenario.py                    # Simulasi skenario "Jika Hujan" (0, 10, 25, 50, 100 mm)
    make_word_report.py            # Pembuat & pengisi otomatis laporan Word (.docx)
```

---

## Rangkuman Kode (`src/` & `scripts/`)

| File | Peran Utama | Fungsi / Kelas Penting |
|---|---|---|
| `src/data_loader.py` | Praproses & pembagian kronologis | `muat_konfigurasi()`, `muat_eksperimen()`, `deteksi_dan_parse_tanggal()` (deteksi otomatis format tanggal), `proses_dan_simpan_data()` (interpolasi linear celah $\le 2$ hari, biarkan celah panjang `NaN`), `bagi_kronologis_dengan_gap()` (split 70/15/15 + gap 30 hari), `buat_lipatan_expanding_cv()`. |
| `src/features.py` | Rekayasa fitur & target tanpa kebocoran | `hitung_api()` (Antecedent Precipitation Index dengan peluruhan $k$), `bangun_fitur_dan_target()` membangun set fitur `F0`–`F5` (lag $Q$, $\Delta Q$, rolling mean, lag hujan $0..N-1$, kumulatif 2/3/7/14/30 hari, API, muka air opsional, $\sin/\cos$ musim) serta target regresi $Q(t+1..3)$ dan klasifikasi `naik` ($> 5\%$). |
| `src/models.py` | Definisi & pelatihan model | `ModelPersistence`, `ModelKlimatologi`, `buat_model_tabular()` (Ridge AR/ARX, Random Forest, XGBoost, LightGBM dengan loss MSE, Huber, & Kuantil `0.1/0.5/0.9`), serta `PembungkusNeural` (`_MLPNet`, `_RNNNet` untuk GRU/LSTM, `_TCNNet` di PyTorch dengan early stopping & multi-seed). |
| `src/evaluate.py` | Evaluasi metrik & visualisasi | `hitung_nse()`, `hitung_kge()`, `hitung_metrik_regresi()` (NSE, KGE, RMSE, MAE, PBIAS, $\text{NSE}_{\log}$, galat debit puncak & waktu puncak), `hitung_metrik_klasifikasi_naik()`, `hitung_pod_far_csi()` (debit tinggi P90/P95), `evaluasi_lengkap()` (per horizon & hari berhujan vs kering), `buat_grafik_diagnostik()`. |
| `src/run_experiments.py` | Orkestrasi eksperimen | Mendukung `--dry-run` (ringkasan tanpa training), `--ulang` (mulai dari awal), serta **resume otomatis** & penyimpanan inkremental per eksperimen ke `results/hasil_eksperimen.csv`, model ke `results/models/*.joblib`, dan plot ke `results/plots/`. |
| `src/scenario.py` & `scripts/scenario.py` | Simulasi "Jika Hujan" | `jalankan_skenario()` memuat model terlatih + model kuantil `E30`/`E32` (P10–P90), menguji skenario hujan `[0, 10, 25, 50, 100]` mm, menampilkan prediksi $+1..+3$ hari, status `NAIK`/`TIDAK NAIK`, dan peringatan ekstrapolasi bila hujan melebihi batas historis (`103,383` mm). |
| `src/make_word_report.py` | Pelaporan Word otomatis | `buat_dokumen_word()` membuat `docs/Catatan_Model_dan_Eksperimen.docx` dan dengan flag `--update-results` otomatis mengisi kolom `NSE`, `RMSE`, `KGE`, dan `F1 Naik` dari `results/hasil_eksperimen.csv`. |

---

## Cara Menjalankan di Windows (PowerShell)

### 1. Siapkan Lingkungan Python
```powershell
cd "D:\7. Machine Learning Hidrologi\proyek"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Periksa Parameter Terlebih Dahulu
Tinjau dan sesuaikan jika perlu:
- `config.yaml` (path data, batas celah interpolasi, koefisien API `k`, ambang naik `5%`, rasio split, `gap_hari`).
- `experiments.yaml` (daftar 48 eksperimen, model, set fitur, jendela, hiperparameter).

### 3. Uji Daftar Eksperimen (`--dry-run`, Tanpa Training)
```powershell
python src/run_experiments.py --dry-run
```

### 4. Jalankan Seluruh Eksperimen (Otomatis Resume)
```powershell
python src/run_experiments.py
```
- Hasil tersimpan **per eksperimen** di `results/hasil_eksperimen.csv`, grafik di `results/plots/`, dan data bersih di `data/processed/`.
- Jika proses terhenti di tengah jalan (misalnya di `E10`), jalankan kembali perintah yang sama: program otomatis melewati eksperimen yang sudah selesai dan melanjutkan sisanya.
- Gunakan `--ulang` untuk menjalankan ulang semua eksperimen dari awal:
```powershell
python src/run_experiments.py --ulang
```

### 5. Isi Otomatis Kolom Hasil pada Laporan Word
```powershell
python src/make_word_report.py --update-results
```

### 6. Jalankan Skenario "Jika Hujan"
```powershell
python scripts/scenario.py --model-id E15
```
Atau masukkan nilai debit & hujan terakhir secara manual:
```powershell
python scripts/scenario.py --model-id E15 --debit-terakhir 45,48,52,50,49,51,55 --hujan-terakhir 5,12,0,3,8,15,2
```
