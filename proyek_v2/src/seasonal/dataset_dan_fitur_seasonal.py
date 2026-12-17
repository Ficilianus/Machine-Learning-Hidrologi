"""
dataset_dan_fitur_seasonal.py
=============================
Membangun dataset bulanan Citarum-Nanjung (2013 & 2015-2022) secara anti-kebocoran:
  - Debit harian PDA BWS Nanjung (2013, 2015-2022; 2014 kosong)
  - Hujan harian IMERG V07B Final Run DAS Skenario A (18.00 WIB t-1 .. 18.00 WIB t)
  - Indeks iklim publik NOAA PSL (Nino3.4, ONI, DMI/IOD, SOI, MJO OMI)
    dengan JEDA RILIS EKSPLISIT 1 BULAN (pada akhir bulan m, nilai terbaru yg rilis = bulan m-1).
  - Bulan dengan >20% hari kosong debit = NaN (tidak diimputasi).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT_V2 = Path(r"D:\7. Machine Learning Hidrologi\proyek_v2")
DATA_DIR = Path(r"D:\7. Machine Learning Hidrologi\dataset\dataset debit n curah hujan")
OUT_SEAS = ROOT_V2 / "results" / "seasonal"
OUT_SEAS.mkdir(parents=True, exist_ok=True)

FILE_DEBIT = DATA_DIR / "merged_MA_PUBDEB_GPM_clean.csv"
FILE_IMERG_A = DATA_DIR / "imerg_v07_halfhourly" / "imerg_v07_final_AB_2013_2022_das.csv"
FILE_IKLIM = DATA_DIR / "iklim_publik" / "indeks_iklim_bulanan_2010_2023.csv"


def hitung_api_harian(p: np.ndarray, decay: float) -> np.ndarray:
    out = np.zeros(len(p), dtype=float)
    acc = 0.0
    for i, val in enumerate(p):
        v = 0.0 if not np.isfinite(val) else float(val)
        acc = decay * acc + v
        out[i] = acc
    return out


def bangun_dataset_bulanan(simpan: bool = True) -> pd.DataFrame:
    # 1. Debit harian (hanya hari valid, reindex kalender penuh 2013-2022)
    df_q = pd.read_csv(FILE_DEBIT)
    df_q["tanggal"] = pd.to_datetime(df_q["date"])
    df_q = df_q[["tanggal", "discharge_m3s"]].rename(columns={"discharge_m3s": "Q"})
    df_q = df_q.drop_duplicates("tanggal").sort_values("tanggal")

    # 2. Hujan harian IMERG V07B DAS Skenario A
    df_p = pd.read_csv(FILE_IMERG_A)
    df_p["tanggal"] = pd.to_datetime(df_p["tanggal"])
    df_p = df_p[["tanggal", "gpm_A_mm"]].rename(columns={"gpm_A_mm": "P_A"})
    df_p = df_p.drop_duplicates("tanggal").sort_values("tanggal")

    # Kalender penuh 2013-01-01 .. 2022-12-31
    cal = pd.DataFrame({"tanggal": pd.date_range("2013-01-01", "2022-12-31", freq="D")})
    df_d = cal.merge(df_q, on="tanggal", how="left").merge(df_p, on="tanggal", how="left")

    # Fitur harian kausal pada akhir bulan: API 30/60/90 & Q_90d (rolling 90 hari kausal, min 45 hari valid)
    df_d["API_30"] = hitung_api_harian(df_d["P_A"].to_numpy(), 0.93)
    df_d["API_60"] = hitung_api_harian(df_d["P_A"].to_numpy(), 0.965)
    df_d["API_90"] = hitung_api_harian(df_d["P_A"].to_numpy(), 0.98)
    df_d["Q_90d"] = df_d["Q"].rolling(window=90, min_periods=45).mean()

    df_d["tahun"] = df_d["tanggal"].dt.year
    df_d["bulan"] = df_d["tanggal"].dt.month
    df_d["ym"] = pd.to_datetime(dict(year=df_d["tahun"], month=df_d["bulan"], day=1))

    # Agregasi bulanan
    rows = []
    for ym, g in df_d.groupby("ym", sort=True):
        n_total = len(g)
        q_valid = g["Q"].dropna()
        p_valid = g["P_A"].dropna()
        frac_miss_q = 1.0 - (len(q_valid) / n_total)
        frac_miss_p = 1.0 - (len(p_valid) / n_total)

        q_ok = frac_miss_q <= 0.20
        p_ok = frac_miss_p <= 0.20

        rows.append({
            "ym": ym,
            "tahun": int(ym.year),
            "bulan": int(ym.month),
            "n_hari_bulan": int(n_total),
            "n_hari_valid_Q": int(len(q_valid)),
            "frac_miss_Q": round(frac_miss_q, 4),
            "Q_mean": float(q_valid.mean()) if q_ok else np.nan,
            "Q_median": float(q_valid.median()) if q_ok else np.nan,
            "Q_max": float(q_valid.max()) if q_ok else np.nan,
            "Q_min": float(q_valid.min()) if q_ok else np.nan,
            "P_total": float(p_valid.sum()) if p_ok else np.nan,
            "n_hari_hujan": int((p_valid >= 1.0).sum()) if p_ok else np.nan,
            # Nilai kondisi awal DAS pada hari terakhir bulan m (waktu terbit T)
            "Q_90d_T": float(g["Q_90d"].iloc[-1]) if q_ok and np.isfinite(g["Q_90d"].iloc[-1]) else np.nan,
            "API_30_T": float(g["API_30"].iloc[-1]) if p_ok else np.nan,
            "API_60_T": float(g["API_60"].iloc[-1]) if p_ok else np.nan,
            "API_90_T": float(g["API_90"].iloc[-1]) if p_ok else np.nan,
        })

    df_m = pd.DataFrame(rows).sort_values("ym").reset_index(drop=True)

    # 3. Gabungkan indeks iklim NOAA dengan JEDA RILIS EKSPLISIT 1 BULAN
    # Pada waktu terbit T = akhir bulan m, indeks bulan m baru rilis awal bulan m+1.
    # Jadi indeks terbaru yang SAH pada akhir bulan m adalah nilai bulan m-1!
    df_c = pd.read_csv(FILE_IKLIM)
    df_c["ym"] = pd.to_datetime(df_c["ym"])
    df_c = df_c.sort_values("ym").reset_index(drop=True)

    # Buat lag 0..3 SETELAH jeda rilis 1 bulan (shift(1) = lag0 rilis, shift(2) = lag1, dst.)
    c_cols = ["nino34", "oni", "dmi", "soi", "mjo_amp", "mjo_pc1", "mjo_pc2"]
    df_c_lag = df_c[["ym"]].copy()
    for col in c_cols:
        for lg in range(4):
            # shift(lg + 1): +1 adalah jeda rilis 1 bulan wajib!
            df_c_lag[f"{col}_rlag{lg}"] = df_c[col].shift(lg + 1)

    df_m = df_m.merge(df_c_lag, on="ym", how="left")

    # Tambahkan fitur siklis bulan & tren indeks waktu
    df_m["t_idx"] = np.arange(len(df_m), dtype=float)
    df_m["sin_bln"] = np.sin(2.0 * np.pi * df_m["bulan"] / 12.0)
    df_m["cos_bln"] = np.cos(2.0 * np.pi * df_m["bulan"] / 12.0)

    if simpan:
        out_csv = OUT_SEAS / "dataset_bulanan_citarum_nanjung.csv"
        df_m.to_csv(out_csv, index=False)
        n_tot = len(df_m)
        n_q_val = int(df_m["Q_mean"].notna().sum())
        n_p_val = int(df_m["P_total"].notna().sum())
        print(f"[DATASET BULANAN] Total bulan kalender: {n_tot} | Bulan Q valid (<=20% miss): {n_q_val} | Bulan P valid: {n_p_val}")
        print(f"                  Bulan Q kosong (NaN): {df_m.loc[df_m['Q_mean'].isna(), 'ym'].dt.strftime('%Y-%m').tolist()}")
        print(f"                  Tersimpan -> {out_csv}")
    return df_m


def buat_fitur_kausal_dalam_fold(
    df_all: pd.DataFrame,
    train_mask: np.ndarray,
    group_fitur: str = "full",
) -> Tuple[pd.DataFrame, Dict[str, pd.Series]]:
    """
    Menghitung fitur anomali Q dan P bulan m, m-1, m-2 RELATIF TERHADAP KLIMATOLOGI
    DATA LATIH SAJA (anti-kebocoran), lalu mengembalikan matriks fitur untuk seluruh baris.
    """
    tr = df_all.loc[train_mask]
    klim_q_mean = tr.groupby("bulan")["Q_mean"].mean()
    klim_q_med = tr.groupby("bulan")["Q_mean"].median()
    klim_p_mean = tr.groupby("bulan")["P_total"].mean()
    klim_q90_mean = tr.groupby("bulan")["Q_90d_T"].mean()

    # Fallback rata-rata global latih jika ada bulan belum muncul di latih (tidak terjadi utk >=2 tahun)
    g_q = float(tr["Q_mean"].mean())
    g_p = float(tr["P_total"].mean())
    g_q90 = float(tr["Q_90d_T"].mean())

    q_anom = df_all["Q_mean"] - df_all["bulan"].map(klim_q_mean).fillna(g_q)
    p_anom = df_all["P_total"] - df_all["bulan"].map(klim_p_mean).fillna(g_p)
    q90_anom = df_all["Q_90d_T"] - df_all["bulan"].map(klim_q90_mean).fillna(g_q90)

    feat = pd.DataFrame(index=df_all.index)
    # Kondisi awal DAS (kausal <= bulan m)
    feat["Q_anom_m0"] = q_anom
    feat["Q_anom_m1"] = q_anom.shift(1)
    feat["Q_anom_m2"] = q_anom.shift(2)
    feat["P_anom_m0"] = p_anom
    feat["P_anom_m1"] = p_anom.shift(1)
    feat["P_anom_m2"] = p_anom.shift(2)
    feat["Q90d_anom"] = q90_anom
    feat["API_30_T"] = df_all["API_30_T"]
    feat["API_60_T"] = df_all["API_60_T"]
    feat["API_90_T"] = df_all["API_90_T"]
    feat["sin_bln"] = df_all["sin_bln"]
    feat["cos_bln"] = df_all["cos_bln"]

    if group_fitur == "das_only":
        pass
    elif group_fitur == "iklim_only":
        feat = feat[["sin_bln", "cos_bln"]].copy()
        for col in ["nino34_rlag0", "nino34_rlag1", "nino34_rlag2", "nino34_rlag3",
                    "dmi_rlag0", "dmi_rlag1", "soi_rlag0", "mjo_amp_rlag0", "mjo_pc1_rlag0", "mjo_pc2_rlag0"]:
            feat[col] = df_all[col]
    else:  # full = DAS + ENSO/IOD/MJO
        for col in ["nino34_rlag0", "nino34_rlag1", "nino34_rlag2", "nino34_rlag3",
                    "dmi_rlag0", "dmi_rlag1", "soi_rlag0", "mjo_amp_rlag0", "mjo_pc1_rlag0", "mjo_pc2_rlag0"]:
            feat[col] = df_all[col]

    klim_info = {
        "q_mean": klim_q_mean,
        "q_med": klim_q_med,
        "p_mean": klim_p_mean,
        "g_q": pd.Series([g_q]),
    }
    return feat, klim_info


if __name__ == "__main__":
    bangun_dataset_bulanan(simpan=True)
