# Proyek Prediksi Debit Harian Citarum–Nanjung (+1, +2, +3 Hari)

Proyek machine learning hidrologi untuk memprediksi debit rata-rata harian Sungai Citarum di Pos Duga Air Nanjung pada horizon **1, 2, dan 3 hari ke depan** serta mengklasifikasikan status **naik / tidak naik** dibanding hari ini.

## Struktur Proyek

```text
proyek/
  config.yaml                      # Semua path & parameter (satu sumber kebenaran)
  experiments.yaml                 # Daftar 48 eksperimen terstruktur
  requirements.txt                 # Dependensi Python
  README.md                        # Panduan ini
  docs/
    Laporan_Pemeriksaan_Data.md    # Hasil Tahap 0 (pemeriksaan data)
    Catatan_Model_dan_Eksperimen.docx
  scripts/
    scenario.py                    # Pembungkus CLI untuk skenario "Jika Hujan"
  src/
    data_loader.py                 # Pembersihan, interpolasi celah pendek, pembagian kronologis
    features.py                    # Rekayasa fitur hidrologi & target regresi/klasifikasi
    models.py                      # Baseline, Ridge, RF, XGBoost, LightGBM, MLP, GRU, LSTM, TCN
    evaluate.py                    # Metrik hidrologi (NSE, KGE, RMSE, POD/FAR/CSI) & plot
    run_experiments.py             # Orkestrasi eksperimen (--dry-run & eksekusi penuh)
    scenario.py                    # Simulasi skenario "Jika Hujan" (0, 10, 25, 50, 100 mm)
    make_word_report.py            # Pembuat & pengisi otomatis laporan Word (.docx)
```

## Cara Menjalankan di Windows (PowerShell)

### 1. Siapkan Lingkungan Python
Buka PowerShell di folder `proyek/`:
```powershell
cd "D:\7. Machine Learning Hidrologi\proyek"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Catatan: jika `xgboost`, `lightgbm`, `optuna`, atau `shap` belum terpasang, pastikan `pip install -r requirements.txt` selesai tanpa galat.)*

### 2. Periksa Parameter Terlebih Dahulu
Tinjau dan sesuaikan jika perlu:
- `config.yaml` (path data, batas celah interpolasi, koefisien API `k`, ambang naik `5%`, rasio split, `gap_hari`).
- `experiments.yaml` (daftar 48 eksperimen, model, set fitur, jendela, hiperparameter).

### 3. Uji Daftar Eksperimen (`--dry-run`, Tanpa Training)
```powershell
python -m src.run_experiments --dry-run
```

### 4. Jalankan Seluruh Eksperimen
```powershell
python -m src.run_experiments
```
Hasil akan tersimpan di `results/hasil_eksperimen.csv`, grafik di `results/plots/`, dan data bersih di `data/processed/`.

### 5. Isi Otomatis Kolom Hasil pada Laporan Word
```powershell
python -m src.make_word_report --update-results
```

### 6. Jalankan Skenario "Jika Hujan"
```powershell
python scripts/scenario.py --model-id E15
```
Atau masukkan nilai debit & hujan terakhir secara manual:
```powershell
python scripts/scenario.py --model-id E15 --debit-terakhir 45,48,52,50,49,51,55 --hujan-terakhir 5,12,0,3,8,15,2
```
