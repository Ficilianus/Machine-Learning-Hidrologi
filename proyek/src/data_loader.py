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


def bangun_jalur_a_p0(
    cfg: Dict[str, Any],
    root_proyek: str | Path = ".",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    P0: Membangun ulang dataset Jalur A dengan LEFT JOIN debit BWS (2013-2022) dan GPM
    pada tanggal, TANPA mensyaratkan tinggi muka air.
    Celah <= 2 hari diinterpolasi linear; celah > 2 hari dibiarkan NaN.
    """
    root = Path(root_proyek)
    folder_mentah = Path(cfg["paths"]["folder_data_mentah"])
    folder_proc = root / cfg["paths"]["folder_processed"]
    folder_proc.mkdir(parents=True, exist_ok=True)
    dcfg = cfg["data"]
    maks_celah = int(cfg["praproses"]["maks_celah_interpolasi_hari"])
    metode = cfg["praproses"]["metode_interpolasi"]

    # Baca debit BWS (Jalur B) mulai 2013-01-01
    df_b = pd.read_csv(folder_mentah / cfg["paths"]["file_jalur_b"])
    df_b["tanggal"] = deteksi_dan_parse_tanggal(df_b[dcfg["kolom_tanggal_b"]], dcfg["format_tanggal_b"])
    df_b = df_b.rename(columns={dcfg["kolom_debit_b"]: "debit"})
    df_b_13 = df_b[df_b["tanggal"] >= pd.Timestamp("2013-01-01")][["tanggal", "debit"]].copy()

    # Baca data GPM + muka air (Jalur A)
    df_a = pd.read_csv(folder_mentah / cfg["paths"]["file_jalur_a"])
    df_a["tanggal"] = deteksi_dan_parse_tanggal(df_a[dcfg["kolom_tanggal_a"]], dcfg["format_tanggal_a"])
    df_a = df_a.rename(columns={
        dcfg["kolom_muka_air_a"]: "muka_air",
        dcfg["kolom_hujan_a"]: "hujan",
        dcfg["kolom_hujan_max_a"]: "hujan_max_sel",
    })

    # LEFT JOIN debit BWS dengan GPM + muka air tanpa mensyaratkan muka_air
    df_join = pd.merge(
        df_b_13,
        df_a[["tanggal", "muka_air", "hujan", "hujan_max_sel"]],
        on="tanggal",
        how="left",
    ).sort_values("tanggal")

    indeks_lengkap = pd.date_range(pd.Timestamp("2013-01-01"), pd.Timestamp("2022-12-31"), freq="D")
    df_full = df_join.set_index("tanggal").reindex(indeks_lengkap)
    df_full.index.name = "tanggal"

    # Penanda muka air hilang (opsional)
    df_full["muka_air_hilang"] = df_full["muka_air"].isna().astype(int)

    # Interpolasi celah <= 2 hari per kolom inti (debit, hujan, hujan_max_sel)
    for col in ["debit", "hujan", "hujan_max_sel"]:
        hilang = df_full[col].isna()
        if hilang.any():
            grp = (hilang != hilang.shift()).cumsum()
            pjg = hilang.groupby(grp).transform("sum")
            celah_panjang = hilang & (pjg > maks_celah)
            df_full[col] = df_full[col].interpolate(method=metode, limit=maks_celah, limit_area="inside")
            df_full.loc[celah_panjang, col] = np.nan

    df_out = df_full.reset_index()
    out_p0 = root / cfg["paths"]["file_jalur_a_p0"]
    df_out.to_csv(out_p0, index=False)

    info = {
        "baris_sebelum_merged_lama": len(df_a),
        "baris_debit_bws_2013_2022": len(df_b_13),
        "total_hari_kalender_2013_2022": len(df_out),
        "debit_tersedia_setelah_p0": int(df_out["debit"].notna().sum()),
        "hujan_tersedia_setelah_p0": int(df_out["hujan"].notna().sum()),
        "muka_air_tersedia": int(df_out["muka_air"].notna().sum()),
        "debit_2014_tersedia": int(df_out[df_out["tanggal"].dt.year == 2014]["debit"].notna().sum()),
        "hujan_2014_tersedia": int(df_out[df_out["tanggal"].dt.year == 2014]["hujan"].notna().sum()),
        "2016_12_31_debit_terisi": bool(pd.notna(df_out.loc[df_out["tanggal"] == "2016-12-31", "debit"].iloc[0])),
        "2017_12_28_31_debit_terisi": int(df_out[df_out["tanggal"].between("2017-12-28", "2017-12-31")]["debit"].notna().sum()),
    }
    return df_out, info


def bagi_tanggal_tetap(
    df_fitur: pd.DataFrame,
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """P1: Pembagian kronologis berdasarkan TANGGAL TETAP agar himpunan uji identik dengan E01-E80."""
    pc = cfg["prasyarat_p1_p3"]
    tgl = pd.to_datetime(df_fitur["tanggal"])
    df_tr = df_fitur[tgl <= pd.Timestamp(pc["tanggal_latih_akhir"])].copy()
    df_va = df_fitur[(tgl >= pd.Timestamp(pc["tanggal_validasi_awal"])) & (tgl <= pd.Timestamp(pc["tanggal_validasi_akhir"]))].copy()
    df_te = df_fitur[(tgl >= pd.Timestamp(pc["tanggal_uji_awal"])) & (tgl <= pd.Timestamp(pc["tanggal_uji_akhir"]))].copy()
    return df_tr, df_va, df_te


def buat_rolling_origin_tahunan(
    df_fitur: pd.DataFrame,
    cfg: Dict[str, Any],
) -> List[Tuple[int, pd.DataFrame, pd.DataFrame]]:
    """P1: Rolling-origin tahunan 5 fold (tahun uji 2018 s.d. 2022, latih memanjang, gap 30 hari)."""
    pc = cfg["prasyarat_p1_p3"]
    gap = int(pc["gap_hari"])
    tgl = pd.to_datetime(df_fitur["tanggal"])
    folds = []
    for yr in pc["rolling_origin_tahun_uji"]:
        awal_uji = pd.Timestamp(f"{int(yr)}-01-01")
        akhir_uji = pd.Timestamp(f"{int(yr)}-12-31")
        akhir_latih = awal_uji - pd.Timedelta(days=gap + 1)
        f_tr = df_fitur[tgl <= akhir_latih].copy()
        f_te = df_fitur[(tgl >= awal_uji) & (tgl <= akhir_uji)].copy()
        if len(f_tr) > 0 and len(f_te) > 0:
            folds.append((int(yr), f_tr, f_te))
    return folds


def periksa_pergeseran_gpm(
    df_a_p0: pd.DataFrame,
    cfg: Dict[str, Any],
) -> Tuple[int, pd.DataFrame]:
    """P2: Pemeriksaan penyelarasan hari GPM (-1, 0, +1 hari) HANYA pada data latih (<= 2020-05-15)."""
    akhir_tr = pd.Timestamp(cfg["prasyarat_p1_p3"]["tanggal_latih_akhir"])
    df_tr = df_a_p0[pd.to_datetime(df_a_p0["tanggal"]) <= akhir_tr].copy()
    df_tr["dQ"] = df_tr["debit"] - df_tr["debit"].shift(1)

    rows = []
    for s in cfg["prasyarat_p1_p3"]["gpm_shift_kandidat"]:
        # shift(s): s=+1 berarti menggeser gpm(t-1) ke posisi t; s=-1 berarti gpm(t+1) ke posisi t
        p_shifted = df_tr["hujan"].shift(int(s))
        rows.append({
            "shift": int(s),
            "corr_Q_pearson": round(float(df_tr["debit"].corr(p_shifted, method="pearson")), 4),
            "corr_Q_spearman": round(float(df_tr["debit"].corr(p_shifted, method="spearman")), 4),
            "corr_dQ_pearson": round(float(df_tr["dQ"].corr(p_shifted, method="pearson")), 4),
        })
    res_df = pd.DataFrame(rows)
    best_shift = int(res_df.loc[res_df["corr_Q_pearson"].idxmax(), "shift"])
    return best_shift, res_df


def hitung_dan_simpan_klimatologi_p3(
    cfg: Dict[str, Any],
    root_proyek: str | Path = ".",
) -> Tuple[pd.DataFrame, float]:
    """
    P3: Menghitung klimatologi musiman log Q (jendela +-15 hari) dan konstanta resesi eksponensial
    HANYA dari data <= tanggal_latih_akhir (termasuk seri panjang 1918-2012 dari Jalur B).
    """
    import json
    root = Path(root_proyek)
    folder_mentah = Path(cfg["paths"]["folder_data_mentah"])
    dcfg = cfg["data"]
    pc = cfg["prasyarat_p1_p3"]
    akhir_tr = pd.Timestamp(pc["tanggal_latih_akhir"])
    w = int(pc["klimatologi_jendela_hari"])

    df_b = pd.read_csv(folder_mentah / cfg["paths"]["file_jalur_b"])
    df_b["tanggal"] = deteksi_dan_parse_tanggal(df_b[dcfg["kolom_tanggal_b"]], dcfg["format_tanggal_b"])
    df_b = df_b.rename(columns={dcfg["kolom_debit_b"]: "debit"})
    df_tr = df_b[df_b["tanggal"] <= akhir_tr].sort_values("tanggal").copy()
    df_tr["log_q"] = np.log(np.maximum(df_tr["debit"], 1e-6))
    df_tr["doy"] = df_tr["tanggal"].dt.dayofyear

    # Tabel klimatologi per hari dalam tahun (1..366) dengan penghalusan jendela melingkar +-w hari
    klim_rows = []
    doy_arr = df_tr["doy"].to_numpy()
    lq_arr = df_tr["log_q"].to_numpy()
    q_arr = df_tr["debit"].to_numpy()
    for d in range(1, 367):
        diff = np.abs(doy_arr - d)
        circ_diff = np.minimum(diff, 366 - diff)
        mask = circ_diff <= w
        sub_lq = lq_arr[mask]
        sub_q = q_arr[mask]
        klim_rows.append({
            "doy": d,
            "mean_log_q": float(np.mean(sub_lq)),
            "std_log_q": float(np.std(sub_lq)),
            "p25_q": float(np.percentile(sub_q, 25)),
            "p50_q": float(np.percentile(sub_q, 50)),
            "p75_q": float(np.percentile(sub_q, 75)),
            "p90_q": float(np.percentile(sub_q, 90)),
            "p95_q": float(np.percentile(sub_q, 95)),
        })
    df_klim = pd.DataFrame(klim_rows)
    out_klim = root / cfg["paths"]["file_klimatologi"]
    out_klim.parent.mkdir(parents=True, exist_ok=True)
    df_klim.to_csv(out_klim, index=False)

    # Estimasi konstanta resesi eksponensial k = median(Q(t+1)/Q(t)) pada periode kering (penurunan berurutan)
    q_next = df_tr["debit"].shift(-1)
    q_prev = df_tr["debit"].shift(1)
    tgl_diff = (df_tr["tanggal"].shift(-1) - df_tr["tanggal"]).dt.days
    mask_resesi = (tgl_diff == 1) & (q_next < df_tr["debit"]) & (df_tr["debit"] < q_prev) & (df_tr["debit"] > 0)
    rasio_resesi = (q_next[mask_resesi] / df_tr.loc[mask_resesi, "debit"]).to_numpy()
    k_resesi = float(np.median(rasio_resesi)) if len(rasio_resesi) > 0 else 0.90

    out_res = root / cfg["paths"]["folder_processed"] / "konstanta_resesi.json"
    with out_res.open("w", encoding="utf-8") as f:
        json.dump({"k_resesi": k_resesi, "n_hari_resesi": int(len(rasio_resesi))}, f, indent=2)

    return df_klim, k_resesi
