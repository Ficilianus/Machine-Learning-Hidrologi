# Laporan Pemeriksaan Data (Tahap 0)

Laporan ini merangkum hasil pemeriksaan awal (hanya membaca, tanpa pelatihan model) terhadap seluruh file pada folder data `D:\7. Machine Learning Hidrologi\dataset\dataset debit n curah hujan`.

---

## 1. Daftar File dan Struktur Data

Di dalam folder data ditemukan **2 file CSV** (tidak ada file curah hujan pos BWS terpisah):

| No | Nama File | Jalur | Jumlah Baris | Rentang Tanggal | Format Tanggal | Kolom & Tipe Data |
|---|---|---|---:|---|---|---|
| 1 | `merged_MA_PUBDEB_GPM_clean.csv` | Jalur A (Debit + Hujan) | 3.282 | `2013-01-01` s.d. `2022-12-31` | `M/D/YYYY` (contoh: `1/13/2013`) | `date` (str), `year` (int64), `water_level_m` (float64), `discharge_m3s` (float64), `gpm_mm` (float64), `gpm_max_cell_mm` (float64), `gpm_n_steps` (int64) |
| 2 | `debit_citarum_nanjung.csv` | Jalur B (Debit saja) | 23.658 | `1918-09-01` s.d. `2022-12-31` | `YYYY-MM-DD` (contoh: `1918-09-01`) | `tanggal` (str), `debit_m3_s` (float64) |

Catatan khusus:
- Kolom `gpm_n_steps` pada Jalur A bernilai konstan `1` di seluruh 3.282 baris sehingga tidak informatif sebagai fitur prediktor.
- Tidak ditemukan nilai kosong (`NaN`/`null`) pada baris yang ada di kedua file.
- Tidak ditemukan tanggal duplikat pada kedua file.

---

## 2. Pemeriksaan Tanggal Hilang, Nilai Negatif, dan Nilai Ekstrem

### a. Tanggal Hilang (Celah Data)
Pada **Jalur A** (`2013-01-01` s.d. `2022-12-31`, total 3.652 hari kalender), terdapat **370 hari hilang**:
1. `2014-01-01` s.d. `2014-12-31` (**365 hari**, seluruh tahun 2014 hilang — celah panjang, tidak boleh diinterpolasi, sampel dibuang).
2. `2016-12-31` (**1 hari** — celah pendek, dapat diisi interpolasi).
3. `2017-12-28` s.d. `2017-12-31` (**4 hari** — celah panjang > 2 hari, tidak diisi interpolasi, sampel dibuang).

Pada **Jalur B** (`1918-09-01` s.d. `2022-12-31`), terdapat celah panjang multi-tahun pada periode historis tanpa pencatatan (`1936`–`1972`, `1989`, `2004`) serta beberapa hari hilang singkat (`2016-12-31`, `2017-12-28`–`31`). Tahun `2014` tersedia lengkap (365 hari) di Jalur B namun tanpa data hujan GPM.

### b. Nilai Negatif & Statistik Ringkas
Tidak ada nilai negatif (`< 0`) pada seluruh kolom numerik di kedua file.

Ringkasan kuantil **Jalur A** ($n = 3.282$):

| Variabel | Satuan | Min | P5 | Median (P50) | Rata-rata | P90 | P95 | P99 | Maks | Jumlah `== 0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `water_level_m` | m | 0,71 | 1,00 | 1,99 | 2,162 | 3,47 | 3,94 | 4,59 | 5,37 | 0 |
| `discharge_m3s` | $\text{m}^3/\text{s}$ | 4,08 | 12,771 | 55,00 | 74,883 | 165,327 | 205,354 | 305,011 | 396,92 | 0 |
| `gpm_mm` | mm | 0,00 | 0,00 | 3,324 | — | 21,781 | 28,803 | 44,158 | 103,383 | 215 |
| `gpm_max_cell_mm` | mm | 0,00 | 0,00 | 12,633 | — | 44,130 | 55,139 | 84,563 | 183,92 | 200 |

Ringkasan **Jalur B** ($n = 23.658$):
- `debit_m3_s`: Min `1,030`, P25 `20,200`, Median `52,165`, Rata-rata `70,869`, P75 `104,943`, Maks `469,290` $\text{m}^3/\text{s}$, SD `63,555`.

---

## 3. Perbandingan Jalur A vs Jalur B (Periode Tumpang Tindih)

Perbandingan dilakukan pada irisan tanggal `2013-01-01` s.d. `2022-12-31` ($n = 3.282$ hari):
- **Korelasi Pearson**: `1.000000`
- **Rata-rata Jalur A**: `74.8829` $\text{m}^3/\text{s}$
- **Rata-rata Jalur B**: `74.8829` $\text{m}^3/\text{s}$
- **Rasio rata-rata (A / B)**: `1.000000`
- **Kecocokan eksak** (`|A - B| < 1e-6`): `3.282 / 3.282` (100%)
- **MAE & Selisih Maksimum**: `0.0000` $\text{m}^3/\text{s}$

**Kesimpulan**: Jalur A dan Jalur B berasal dari **stasiun yang sama persis** (Pos Duga Air Citarum–Nanjung) dengan satuan yang konsisten ($\text{m}^3/\text{s}$). Meskipun demikian, sesuai rancangan, Jalur A (2013–2022, debit + hujan) dan Jalur B (1918–2022, debit saja) tetap dipisahkan jalurnya: Jalur A untuk pemodelan hujan-ke-debit, sedangkan Jalur B untuk baseline autoregresif jangka panjang dan analisis kestasioneran.

---

## 4. Hubungan `water_level_m` dan `discharge_m3s`

- **Korelasi Pearson** (`water_level_m` vs `discharge_m3s`): `0.924888`
- **Korelasi Spearman**: `0.912485`
- **Korelasi log-log** ($\ln H$ vs $\ln Q$): `0.897477`

**Implikasi pemodelan**: Kedua variabel sangat berkorelasi (kolinear) karena debit diturunkan dari lengkung debit (rating curve) terhadap tinggi muka air. Pada `Q(t)` hari ini sudah terkandung hampir seluruh informasi `H(t)`. Oleh karena itu, `water_level_m` dijadikan fitur opsional (Set Fitur `F3`) dan diuji **dengan vs tanpa** fitur muka air untuk mengukur nilai tambah serta mengantisipasi kolinearitas.

---

## 5. Pemeriksaan Batas Hari Hujan GPM (UTC vs WIB) terhadap Debit Harian

Korelasi silang antara curah hujan satelit GPM (`gpm_mm`) pada pergeseran waktu berbeda terhadap debit harian `Q(t)` dan perubahan debit $\Delta Q(t) = Q(t) - Q(t-1)$ pada Jalur A:

| Pergeseran Hujan | Korelasi vs $Q(t)$ | Korelasi vs $\Delta Q(t)$ | Interpretasi |
|---|---:|---:|---|
| `gpm(t + 1)` (lag -1) | `0.2811` | `0.0515` | Lemah (hujan besok tidak menyebabkan debit hari ini) |
| `gpm(t)` (lag 0) | `0.3527` | `0.1625` | Sedang (efek sebagian hari sama / batas hari UTC–WIB) |
| `gpm(t - 1)` (lag +1) | **`0.5072`** | **`0.3504`** | **Paling kuat** — puncak respons debit terjadi 1 hari setelah hujan |
| `gpm(t - 2)` (lag +2) | `0.4519` | `-0.1273` | Mulai surut ($\Delta Q < 0$) |
| `gpm(t - 3)` (lag +3) | `0.4034` | `-0.1112` | Fase resesi berlanjut |

**Kesimpulan**: Puncak korelasi pada `gpm(t-1)` konsisten dengan waktu konsentrasi DAS Citarum–Nanjung (~1 hari) sekaligus mengakomodasi potensi pergeseran batas hari akumulasi GPM (UTC) vs pencatatan pos duga air (WIB, UTC+7). Oleh karena itu, fitur hujan wajib mencakup `lag 0` hingga `lag N` hari serta akumulasi/API.
