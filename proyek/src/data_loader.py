"""
Modul pemuatan, validasi, praproses, dan pembagian data kronologis.

Fungsi utama:
- Memuat konfigurasi dari config.yaml menggunakan pathlib.
- Mendeteksi format tanggal secara otomatis dan memvalidasi konsistensi data.
- Menyusun deret waktu harian lengkap untuk Jalur A (2013-2022) dan Jalur B (1918-2022).
- Mengisi celah pendek (<= maks_celah_interpolasi_hari) dengan interpolasi linear,
  serta menandai celah panjang agar sampelnya dibuang (tidak diinterpolasi).
- Membagi data secara kronologis (latih/validasi/uji) dengan celah (gap) sepanjang
  jendela fitur agar tidak terjadi kebocoran data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml


def muat_konfigurasi(path_config: str | Path = "config.yaml") -> Dict[str, Any]:
    """Memuat file config.yaml dan mengembalikan dictionary konfigurasi."""
    p = Path(path_config)
    if not p.exists():
        raise FileNotFoundError(f"File konfigurasi tidak ditemukan: {p.resolve()}")
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def muat_eksperimen(path_exp: str | Path = "experiments.yaml") -> List[Dict[str, Any]]:
    """Memuat daftar eksperimen dari experiments.yaml."""
    p = Path(path_exp)
    if not p.exists():
        raise FileNotFoundError(f"File eksperimen tidak ditemukan: {p.resolve()}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("eksperimen", [])


def deteksi_dan_parse_tanggal(
    seri_tanggal: pd.Series,
    format_eksplisit: Optional[str] = None,
) -> pd.Series:
    """
    Mendeteksi format tanggal secara otomatis dari sampel dan memvalidasi seluruh baris.
    Tidak menebak secara membabi buta: menguji kandidat format umum lalu memverifikasi 0 NaT.
    """
    if format_eksplisit:
        parsed = pd.to_datetime(seri_tanggal, format=format_eksplisit, errors="raise")
        return parsed

    kandidat_format = ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y"]
    for fmt in kandidat_format:
        parsed = pd.to_datetime(seri_tanggal, format=fmt, errors="coerce")
        if parsed.notna().all():
            return parsed

    # Fallback ke parser pandas bila format campuran, tetap wajib validasi 0 NaT
    parsed = pd.to_datetime(seri_tanggal, errors="coerce")
    if parsed.isna().any():
        jumlah_gagal = int(parsed.isna().sum())
        contoh = seri_tanggal[parsed.isna()].head(3).tolist()
        raise ValueError(f"Gagal mem-parse {jumlah_gagal} tanggal. Contoh: {contoh}")
    return parsed


def _susun_deret_harian_dan_interpolasi(
    df: pd.DataFrame,
    kolom_tanggal: str,
    kolom_nilai: List[str],
    maks_celah: int,
    metode_interp: str = "linear",
) -> pd.DataFrame:
    """
    Menyusun indeks harian lengkap [min_date..max_date].
    Celah <= maks_celah hari diisi interpolasi; celah > maks_celah dibiarkan NaN.
    Menambahkan kolom boolean `is_celah_panjang` dan `is_interpolasi`.
    """
    df = df.sort_values(kolom_tanggal).drop_duplicates(subset=[kolom_tanggal]).copy()
    indeks_lengkap = pd.date_range(
        start=df[kolom_tanggal].min(),
        end=df[kolom_tanggal].max(),
        freq="D",
    )
    df_full = df.set_index(kolom_tanggal).reindex(indeks_lengkap)
    df_full.index.name = "tanggal"

    # Tandai baris yang awalnya hilang sebelum interpolasi
    hilang_awal = df_full[kolom_nilai[0]].isna()
    df_full["is_interpolasi"] = False
    df_full["is_celah_panjang"] = False

    if hilang_awal.any():
        grup_hilang = (hilang_awal != hilang_awal.shift()).cumsum()
        panjang_grup = hilang_awal.groupby(grup_hilang).transform("sum")
        celah_pendek = hilang_awal & (panjang_grup <= maks_celah)
        celah_panjang = hilang_awal & (panjang_grup > maks_celah)

        df_full.loc[celah_pendek, "is_interpolasi"] = True
        df_full.loc[celah_panjang, "is_celah_panjang"] = True

        # Interpolasi semua kolom nilai, lalu kembalikan NaN pada celah panjang
        for col in kolom_nilai:
            df_full[col] = df_full[col].interpolate(method=metode_interp, limit=maks_celah, limit_area="inside")
            df_full.loc[celah_panjang, col] = np.nan

    return df_full.reset_index()


def proses_dan_simpan_data(cfg: Dict[str, Any], root_proyek: str | Path = ".") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Menjalankan Tahap 1 (praproses) untuk Jalur A dan Jalur B,
    lalu menyimpan hasilnya ke folder data/processed/.
    """
    root = Path(root_proyek)
    folder_mentah = Path(cfg["paths"]["folder_data_mentah"])
    folder_proc = root / cfg["paths"]["folder_processed"]
    folder_proc.mkdir(parents=True, exist_ok=True)

    maks_celah = int(cfg["praproses"]["maks_celah_interpolasi_hari"])
    metode = cfg["praproses"]["metode_interpolasi"]
    dcfg = cfg["data"]

    # --- Jalur A: Debit + Hujan (2013 - 2022) ---
    df_a_raw = pd.read_csv(folder_mentah / cfg["paths"]["file_jalur_a"])
    df_a_raw["_tgl"] = deteksi_dan_parse_tanggal(df_a_raw[dcfg["kolom_tanggal_a"]], dcfg["format_tanggal_a"])
    df_a_raw = df_a_raw.rename(columns={
        dcfg["kolom_debit_a"]: "debit",
        dcfg["kolom_muka_air_a"]: "muka_air",
        dcfg["kolom_hujan_a"]: "hujan",
        dcfg["kolom_hujan_max_a"]: "hujan_max_sel",
    })
    kolom_a = ["debit", "muka_air", "hujan", "hujan_max_sel"]
    df_a_clean = _susun_deret_harian_dan_interpolasi(df_a_raw[["_tgl"] + kolom_a], "_tgl", kolom_a, maks_celah, metode)
    df_a_clean.to_csv(folder_proc / "jalur_a_bersih.csv", index=False)

    # --- Jalur B: Debit saja (1918 - 2022) ---
    df_b_raw = pd.read_csv(folder_mentah / cfg["paths"]["file_jalur_b"])
    df_b_raw["_tgl"] = deteksi_dan_parse_tanggal(df_b_raw[dcfg["kolom_tanggal_b"]], dcfg["format_tanggal_b"])
    df_b_raw = df_b_raw.rename(columns={dcfg["kolom_debit_b"]: "debit"})
    df_b_clean = _susun_deret_harian_dan_interpolasi(df_b_raw[["_tgl", "debit"]], "_tgl", ["debit"], maks_celah, metode)
    df_b_clean.to_csv(folder_proc / "jalur_b_bersih.csv", index=False)

    return df_a_clean, df_b_clean


def bagi_kronologis_dengan_gap(
    df_fitur: pd.DataFrame,
    rasio_latih: float = 0.70,
    rasio_validasi: float = 0.15,
    gap_baris: int = 30,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Membagi dataframe fitur yang sudah terurut kronologis menjadi latih, validasi, dan uji
    dengan menyisipkan celah (gap) sebanyak `gap_baris` di antara himpunan agar tidak bocor.
    """
    n = len(df_fitur)
    batas_latih = int(n * rasio_latih)
    batas_val = int(n * (rasio_latih + rasio_validasi))

    df_train = df_fitur.iloc[:batas_latih].copy()
    val_start = min(batas_latih + gap_baris, batas_val)
    df_val = df_fitur.iloc[val_start:batas_val].copy()
    test_start = min(batas_val + gap_baris, n)
    df_test = df_fitur.iloc[test_start:].copy()

    if len(df_train) == 0 or len(df_val) == 0 or len(df_test) == 0:
        raise ValueError(
            f"Pembagian kronologis menghasilkan partisi kosong: "
            f"train={len(df_train)}, val={len(df_val)}, test={len(df_test)}"
        )
    return df_train, df_val, df_test


def buat_lipatan_expanding_cv(
    df_train_val: pd.DataFrame,
    jumlah_fold: int = 4,
    gap_baris: int = 30,
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Membuat lipatan walk-forward / expanding-window cross-validation pada data latih+validasi.
    """
    n = len(df_train_val)
    ukuran_blok = n // (jumlah_fold + 1)
    folds: List[Tuple[pd.DataFrame, pd.DataFrame]] = []
    for k in range(1, jumlah_fold + 1):
        train_end = ukuran_blok * k
        val_start = train_end + gap_baris
        val_end = min(ukuran_blok * (k + 1) + gap_baris, n)
        if val_start < val_end and train_end > 0:
            folds.append((df_train_val.iloc[:train_end].copy(), df_train_val.iloc[val_start:val_end].copy()))
    return folds
