# Laporan Pemeriksaan Data Tambahan (Pra-Eksperimen)

Dokumen ini memuat hasil pemeriksaan lanjutan (Pemeriksaan 1 s.d. 5) terhadap dataset Sungai Citarum–Nanjung dan kualitas kode proyek **tanpa menjalankan pelatihan model**. Semua angka statistik di bawah dihitung langsung dari data mentah; bagian interpretasi/hipotesis ditandai eksplisit sebagai **Dugaan**.

---

## Pemeriksaan 1: Celah Data Jalur B (`debit_citarum_nanjung.csv`)

Rentang tanggal Jalur B adalah `1918-09-01` s.d. `2022-12-31` (`38.108` hari kalender), dengan `23.658` hari tersedia (`62,08%`) dan `14.450` hari hilang (`37,92%`).

### a. Ringkasan Kelengkapan per Tahun
Dari `105` tahun kalender (`1918`–`2022`):
- **62 tahun** lengkap 100%.
- **43 tahun** tidak lengkap:

| Tahun | Total Hari | Tersedia | Hilang | Kelengkapan (%) | Keterangan |
|---|---:|---:|---:|---:|---|
| 1918 | 122 | 121 | 1 | 99,18% | Mulai `1918-09-01`, hilang `1918-12-02` |
| 1936–1972 | 13.515 | 0 | 13.515 | 0,00% | 37 tahun berturut-turut tanpa arsip |
| 1973 | 365 | 167 | 198 | 45,75% | Mulai lagi `1973-07-18` |
| 1989 | 365 | 0 | 365 | 0,00% | 1 tahun penuh tanpa arsip |
| 2004 | 366 | 0 | 366 | 0,00% | 1 tahun penuh tanpa arsip |
| 2016 | 366 | 365 | 1 | 99,73% | Hilang `2016-12-31` |
| 2017 | 365 | 361 | 4 | 98,90% | Hilang `2017-12-28` s.d. `2017-12-31` |

### b. Daftar Celah Berurutan > 30 Hari
1. `1936-01-01` s.d. `1973-07-17` (**13.713 hari**)
2. `1989-01-01` s.d. `1989-12-31` (**365 hari**)
3. `2004-01-01` s.d. `2004-12-31` (**366 hari**)

### c. Ketersediaan Hari Hilang Jalur A di Jalur B
- **Tahun 2014**: **Tersedia lengkap 365/365 hari di Jalur B** (min `8,20`, maks `468,10`, rata-rata `102,32` $\text{m}^3/\text{s}$).
- **`2016-12-31`**: Tidak tersedia di Jalur B (`0/1`).
- **`2017-12-28` s.d. `2017-12-31`**: Tidak tersedia di Jalur B (`0/4`).
- **Usulan**: Jalur A **sebaiknya tidak ditambal dari Jalur B untuk tahun 2014**, karena meskipun debit 2014 tersedia di Jalur B, data hujan GPM dan tinggi muka air untuk tahun 2014 tidak ada di file Jalur A. Untuk `2016-12-31` (1 hari), interpolasi linear pada praproses Jalur A sudah memadai.

### d. Grafik Kelengkapan dan Deret Waktu Jalur B
- Grafik kelengkapan per tahun: `results/pemeriksaan/p1_kelengkapan_jalur_b.png`
- Grafik deret waktu debit + celah > 30 hari: `results/pemeriksaan/p1_timeseries_jalur_b.png`

### e. Rentang Kontinu Terpanjang (Tanpa Celah > 30 Hari)
1. **`2005-01-01` s.d. `2022-12-31`** (`6.574` hari kalender, `6.569` hari data, ~18 tahun) — terpanjang.
2. `1918-09-01` s.d. `1935-12-31` (`6.331` hari kalender, `6.330` hari data, ~17,3 tahun).
3. `1973-07-18` s.d. `1988-12-31` (`5.646` hari kalender, `5.646` hari data, ~15,5 tahun).
4. `1990-01-01` s.d. `2003-12-31` (`5.113` hari kalender, `5.113` hari data, 14 tahun).

*Kegunaan untuk baseline autoregresif*: Segmen `2005–2022` (18 tahun kontinu) dan ketiga segmen lainnya memungkinkan pelatihan model autoregresif jangka panjang dengan konteks historis jauh lebih besar daripada Jalur A (2013–2022) tanpa memaksakan interpolasi melintasi celah multi-tahun.

### f. Uji Kestasioneran Sederhana per Dekade

| Dekade | Jumlah Hari ($n$) | Rata-rata ($\text{m}^3/\text{s}$) | Median ($\text{m}^3/\text{s}$) | Persentil 95 ($\text{m}^3/\text{s}$) |
|---|---:|---:|---:|---:|
| 1910-an (1918–1919) | 486 | 76,69 | 49,20 | 204,75 |
| 1920-an | 3.653 | 63,06 | 46,80 | 179,00 |
| 1930-an | 2.191 | 72,65 | 51,20 | 209,50 |
| 1970-an | 2.358 | 73,15 | 53,90 | 201,15 |
| 1980-an | 3.288 | 71,64 | 56,40 | 185,00 |
| 1990-an | 3.652 | 70,28 | 54,00 | 188,31 |
| 2000-an | 3.287 | 68,85 | 46,20 | 211,65 |
| 2010-an | 3.647 | 79,79 | 55,10 | 223,70 |
| 2020-an (2020–2022) | 1.096 | 61,83 | 51,10 | 154,25 |

Terlihat pergeseran yang jelas pada periode terkini: dekade **2010-an** memiliki rata-rata (`79,79`) dan P95 (`223,70`) tertinggi, sedangkan **2020–2022** turun tajam menjadi rata-rata `61,83` dan P95 `154,25` $\text{m}^3/\text{s}$. Ini berdampak langsung pada evaluasi debit ekstrem di himpunan uji (lihat Pemeriksaan 4).

---

## Pemeriksaan 2: Hubungan Muka Air dan Debit (Jalur A)

### a & b. Scatter dan Fit Lengkung Debit $Q = a(H - H_0)^b$ per Tahun
- Grafik scatter per tahun: `results/pemeriksaan/p2_scatter_hq_per_tahun.png`

| Tahun | $n$ | $r$ Pearson | $a$ | $H_0$ | $b$ | $R^2$ | RMSE ($\text{m}^3/\text{s}$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2013 | 365 | 0,9648 | 5,143 | -0,352 | 2,570 | **0,9996** | 1,84 |
| 2015 | 365 | 0,9784 | 20,419 | 0,393 | 1,843 | **0,9962** | 3,57 |
| 2016 | 365 | 0,9883 | 14,776 | 0,265 | 2,026 | **0,9995** | 1,30 |
| 2017 | 361 | 0,9299 | 6,982 | -0,031 | 2,396 | **0,9279** | 15,47 |
| 2018 | 365 | 0,9372 | 35,008 | 0,542 | 1,299 | **0,8842** | 17,62 |
| 2019 | 365 | 0,9883 | 20,086 | 0,453 | 1,858 | **0,9997** | 1,50 |
| 2020 | 366 | 0,9637 | 10,277 | -0,422 | 2,238 | **0,9733** | 8,54 |
| 2021 | 365 | 0,9166 | 1,293 | -2,000 | 3,074 | **0,8733** | 14,25 |
| 2022 | 365 | 0,9789 | 8,308 | -0,104 | 2,313 | **0,9985** | 1,10 |

### c. Residual terhadap Waktu
- Grafik residual lengkung global ($a=3,682$, $H_0=-0,863$, $b=2,567$): `results/pemeriksaan/p2_residual_hq_waktu.png`
- 9 dari 10 hari dengan residual absolut terbesar terjadi pada tahun **2021** (khususnya Mei dan November 2021, misalnya `2021-11-28`: $H=3,49$ m, $Q_{\text{obs}}=264,00$ vs $Q_{\text{global}}=160,54$, selisih $+103,46$ $\text{m}^3/\text{s}$) dan 1 hari pada `2018-02-26` ($H=4,47$ m, $Q_{\text{obs}}=191,46$ vs $Q_{\text{global}}=270,35$, selisih $-78,89$ $\text{m}^3/\text{s}$).

### d. Kesimpulan
- **Fakta**: Pada tahun 2013, 2015, 2016, 2019, dan 2022 hubungan $H$–$Q$ mengikuti satu lengkung debit dengan sangat ketat ($R^2 \ge 0,996$, RMSE $1,1$–$3,6$ $\text{m}^3/\text{s}$), namun parameter $a, H_0, b$ bergeser antar tahun. Pada 2017, 2018, dan 2021, satu lengkung tahunan saja tidak cukup ($R^2 = 0,87$–$0,93$).
- **Dugaan**: Penurunan $R^2$ gabungan (`0,9249`) bukan disebabkan oleh derau acak semata, melainkan **dugaan** adanya pembaruan/kalibrasi ulang lengkung debit antar tahun (atau di tengah tahun pada 2017, 2018, 2021), perubahan penampang sungai/sedimentasi, atau perbedaan metode agregasi harian antara TMA dan PUBDEB.

### e. Rekomendasi
`water_level_m` pada `lag >= 0` (hingga hari $t$, bukan $t+h$) aman secara kausalitas waktu untuk memprediksi $Q(t+1..3)$, tetapi karena kolinear dengan $Q(t)$ dan lengkungnya bergeser antar tahun (terutama di periode uji 2021–2022), fitur ini harus tetap diuji secara komparatif (**dengan vs tanpa muka air**, yaitu `F3/F5` vs `F2/F4`, sesuai rencana eksperimen).

---

## Pemeriksaan 3: Pergeseran Hari Hujan GPM

### a, b, c. Tabel Korelasi $gpm(t+k)$ terhadap $Q(t)$ dan $\Delta Q(t)$
*(Catatan: $k = -1$ berarti hujan kemarin $gpm(t-1)$ terhadap debit hari ini $Q(t)$.)*

**Semua Hari ($n = 3.282$)**:

| $k$ | `gpm` vs $Q$ (Pearson) | `gpm` vs $Q$ (Spearman) | `gpm` vs $\Delta Q$ (Pearson) | `gpm` vs $\Delta Q$ (Spearman) | `gpmMax` vs $Q$ (Pearson) | `gpmMax` vs $\Delta Q$ (Pearson) |
|---:|---:|---:|---:|---:|---:|---:|
| -3 | 0,4034 | 0,5692 | -0,1112 | -0,1414 | 0,4335 | -0,0892 |
| -2 | 0,4519 | 0,5973 | -0,1273 | -0,1232 | 0,4725 | -0,0968 |
| **-1** | **0,5072** | **0,6146** | **0,3504** | **0,1616** | **0,5144** | **0,2961** |
| 0 | 0,3527 | 0,5354 | 0,1625 | 0,0998 | 0,3838 | 0,1534 |
| +1 | 0,2811 | 0,4792 | 0,0515 | 0,0478 | 0,3162 | 0,0662 |
| +2 | 0,2580 | 0,4421 | 0,0442 | 0,0110 | 0,2867 | 0,0434 |
| +3 | 0,2386 | 0,4173 | 0,0635 | 0,0057 | 0,2678 | 0,0672 |

**Perbandingan Musim & Hujan Lebat**:
- **Musim Hujan (Nov–Apr, $n=1.626$)**: puncak tetap di $k = -1$ (`gpm` vs $Q$ Pearson `0,3991`, Spearman `0,4146`; vs $\Delta Q$ Pearson `0,3892`).
- **Musim Kemarau (Mei–Okt, $n=1.656$)**: puncak tetap di $k = -1$ (`gpm` vs $Q$ Pearson `0,4906`, Spearman `0,5169`; vs $\Delta Q$ Pearson `0,3508`).
- **Hujan Lebat ($gpm(t-1) > P90 = 21,78$ mm, $n=329$)**: lonjakan kenaikan debit ($\Delta Q$) paling kuat tetap terjadi pada $k = -1$ (Pearson `0,2911`, Spearman `0,2502`), lalu berbalik negatif (resesi) pada $k = -2$ (`-0,2038`).
- Grafik: `results/pemeriksaan/p3_korelasi_lag_gpm.png`

### d. Konvensi Hari UTC vs WIB (Dugaan)
- **Dugaan**: Hari kalender GPM umumnya diakumulasi dalam **UTC (00:00–24:00 UTC)**, yang setara dengan **07:00 WIB hari tersebut s.d. 07:00 WIB hari berikutnya**. Sementara itu, pencatatan harian pos duga air di Indonesia umumnya mengacu pada waktu lokal (**WIB**). Hujan sore/malam hari $t-1$ di WIB sebagian tercatat sebagai hari $t-1$ UTC, dan respons aliran permukaan DAS Citarum Hulu–Nanjung tiba di hilir ~12–24 jam kemudian. Kombinasi waktu konsentrasi DAS (~1 hari) dan perbedaan batas hari UTC–WIB **diduga** menjelaskan mengapa `gpm(t-1)` memiliki korelasi tertinggi terhadap $Q(t)$ dan $\Delta Q(t)$.

### e. Rekomendasi Fitur Hujan
- `lag 0` dan `lag 1` wajib masuk ke seluruh set fitur hujan (`F1` ke atas) — sudah terpenuhi untuk `jendela >= 2`.
- Sebaiknya **ditambahkan fitur akumulasi hujan 2 hari terakhir (`P_sum_2`)** pada set fitur `F1` juga (saat ini `P_sum_2` baru ada di `F2`), serta pada eksperimen `jendela=1` perlu diperhatikan bahwa `lag 1` tidak tersedia jika `jendela=1`.

---

## Pemeriksaan 4: Kelayakan Data untuk Pembagian dan Evaluasi

### a. Sebaran Tanggal & Kejadian Debit Tinggi pada Pembagian 70/15/15 (`gap = 30` hari)
Dengan `jendela = 7`, jumlah sampel valid setelah membuang celah panjang (tahun 2014 & akhir 2017) adalah `3.187` baris. Ambang debit tinggi dari **data latih** adalah:
- `P90_latih = 184,85` $\text{m}^3/\text{s}$
- `P95_latih = 224,10` $\text{m}^3/\text{s}$

| Himpunan | Rentang Tanggal | Jumlah Baris ($n$) | Hari $\ge$ P90 (`184,85`) | Hari $\ge$ P95 (`224,10`) |
|---|---|---:|---:|---:|
| Latih | `2013-01-30` s.d. `2020-05-15` | 2.230 | 223 | 112 |
| Validasi | `2020-06-15` s.d. `2021-09-05` | 448 | **3** | **2** |
| Uji | `2021-10-06` s.d. `2022-12-28` | 449 | **5** | **1** |

### b. Temuan & Alternatif
- **Temuan**: Jumlah hari debit tinggi pada himpunan uji hanya **5 hari ($\ge$ P90)** dan **1 hari ($\ge$ P95)** — **jauh di bawah batas minimal 30 kejadian**. Penyebabnya adalah periode 2020–2022 memiliki debit puncak yang jauh lebih rendah dibanding 2013–2019. Akibatnya, metrik `POD`, `FAR`, dan `CSI` pada himpunan uji tunggal tidak stabil secara statistik.
- **Alternatif yang diusulkan**:
  1. Menjadikan **expanding-window / walk-forward cross-validation** (`cv_expanding_folds: 4` atau `5`, yang mencakup tahun-tahun basah 2016–2019 di fold validasi) sebagai evaluasi utama untuk metrik kejadian debit tinggi (`POD/FAR/CSI`), sementara split uji akhir tetap dilaporkan sebagai evaluasi *out-of-time* terkini.
  2. Atau mengubah rasio split menjadi `60/15/25` agar himpunan uji mencakup lebih banyak periode sebelum 2021.

### c. Perkiraan Ulang Waktu Jalan (Estimasi)
*(Catatan: angka di bawah adalah **estimasi** untuk CPU laptop standar, bukan hasil pengukuran.)*
- Pada `config.yaml` saat ini, `pencarian_hiperparameter.aktif_default: false` (`0` trial Optuna dijalankan secara default) dan `seeds_neural` berisi `3` seed (`[42, 123, 2024]`).
- Rincian beban `48` eksperimen di `experiments.yaml`:
  - `6` baseline (`persistence`, `klimatologi`, `ridge` incl. Jalur B): ~5–15 detik total
  - `28` model pohon (`6 RF`, `14 XGBoost`, `8 LightGBM`) termasuk 4-fold expanding CV: ~3–8 menit
  - `12` eksperimen neural (`MLP`, `GRU`, `LSTM`, `TCN`) $\times$ `3` seed = `36` kali training PyTorch + early stopping: ~5–14 menit
- **Perkiraan total rentang waktu jalan (Optuna nonaktif)**: **minimum ~8 menit, maksimum ~22 menit** pada CPU standar.
- *(Jika `pencarian_hiperparameter.aktif_default` diubah ke `true` dengan `jumlah_trial: 10`, waktu jalan untuk model yang di-tuning akan meningkat sekitar 5–10x lipat menjadi ~45–120 menit.)*

---

## Pemeriksaan 5: Kualitas Kode (Tanpa Training)

- **5a (`--dry-run` & uji statis/unit)**:
  - Seluruh 7 modul `src/` berhasil diimpor tanpa galat.
  - Uji unit ringan (tanpa training) lulus untuk: deteksi format tanggal, interpolasi celah 1–2 hari vs pembiaran celah >2 hari, verifikasi 0 kebocoran masa depan pada `bangun_fitur_dan_target`, pembagian kronologis dengan gap, dan perhitungan metrik regresi.
  - `python -m src.run_experiments --dry-run` mencetak 48 eksperimen (72 eksekusi termasuk 3 seed neural) tanpa melatih model apa pun.
- **5b (Pemeriksaan kebocoran data)**:
  - `StandardScaler` hanya di-`fit` pada data latih (`X_tr`) dan di-`transform` pada validasi/uji.
  - Fitur pada `features.py` hanya memakai `shift(lag)` dengan `lag >= 0` (data hingga hari $t$), dan target memakai `shift(-h)` untuk $t+1..3$.
  - Hujan masa depan ($t+h$) **tidak pernah** digunakan pada fitur observasi.
- **5c (Penyimpanan inkremental)**:
  - `src/run_experiments.py` telah diperbaiki agar menyimpan `results/hasil_eksperimen.csv` **setiap selesai 1 eksperimen** (bukan hanya di akhir seluruh loop), sehingga hasil tetap aman bila proses terhenti di tengah jalan.

---

## Usulan Perubahan `config.yaml` dan `experiments.yaml` *(Belum Diterapkan)*

1. **`config.yaml` — Aktifkan evaluasi lengkap expanding-window CV**:
   - *Usulan*: Tambahkan opsi evaluasi metrik penuh (termasuk `POD`, `FAR`, `CSI`) pada setiap fold expanding-window CV, bukan hanya `cv_NSE_h1`.
   - *Alasan*: Himpunan uji `2021-10` s.d. `2022-12` hanya memiliki 5 hari $\ge P90$ dan 1 hari $\ge P95$, sehingga evaluasi kejadian ekstrem membutuhkan lipatan CV multi-tahun.
2. **`experiments.yaml` — Pastikan `jendela >= 2` untuk set fitur hujan (`F1`) atau masukkan `P_lag_1` eksplisit**:
   - *Usulan*: Pada `E18` (`jendela: 1`, `set_fitur: F2`), pertimbangkan menaikkan `jendela` menjadi `2` atau memastikan fitur `P_lag_1` tetap tersedia sebagai pembanding minimal hujan.
   - *Alasan*: Korelasi hujan paling kuat terhadap debit terjadi pada `lag 1` (`gpm(t-1)`), bukan `lag 0`.
3. **`config.yaml` — Tetapkan `pencarian_hiperparameter.aktif_default: false` untuk run pertama**:
   - *Usulan*: Pertahankan `false` pada eksekusi awal 48 eksperimen, lalu aktifkan Optuna hanya pada 2–3 model terbaik.
   - *Alasan*: Menghemat waktu komputasi secara signifikan (~8–22 menit vs >1 jam).

---

## Ringkasan 5 Temuan Terpenting

1. **Jalur A dan Jalur B identik di periode tumpang tindih, namun Jalur A tidak perlu ditambal data 2014 dari Jalur B** — *[Tingkat keyakinan: **Pasti**]* (korelasi $1,000000$; tahun 2014 tersedia di Jalur B tetapi tidak memiliki data hujan GPM/TMA untuk pemodelan hujan-debit).
2. **Himpunan uji terkini (2021–2022) sangat kekurangan kejadian debit tinggi (hanya 5 hari $\ge P90$ dan 1 hari $\ge P95$)** — *[Tingkat keyakinan: **Pasti**]* (sehingga evaluasi kejadian ekstrem wajib mengandalkan expanding-window CV, bukan split uji tunggal).
3. **Puncak respons debit terhadap hujan GPM terjadi pada `gpm(t-1)` ($r=0,5072$) di semua musim** — *[Tingkat keyakinan: **Pasti** untuk pola korelasi; **Dugaan** bahwa penyebabnya adalah gabungan waktu konsentrasi DAS ~1 hari dan pergeseran batas hari UTC–WIB]*.
4. **Hubungan $H$–$Q$ per tahun sangat ketat di sebagian besar tahun ($R^2 > 0,996$), tetapi bergeser antar tahun dan menyimpang di 2017, 2018, 2021 ($R^2 = 0,87$–$0,93$)** — *[Tingkat keyakinan: **Pasti** untuk pergeseran $R^2$; **Dugaan** bahwa penyebabnya adalah pembaruan lengkung debit atau perbedaan metode agregasi harian]*.
5. **Pengaruh kebijakan operasi waduk/irigasi atau perubahan tutupan lahan terhadap penurunan debit 2020–2022** — *[Tingkat keyakinan: **Belum cukup data**]* (data debit/hujan saja tanpa data operasi waduk atau tata guna lahan tidak cukup untuk memastikan penyebab fisik penurunan P95 pada 2020–2022).
