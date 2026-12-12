"""
Pipeline data ketat anti-kebocoran (Proyek V2).

Aturan wajib:
1. Reindex ke kalender harian penuh; tandai celah. Jendela tidak melompati celah.
2. Target hilang TIDAK diimputasi.
3. Fitur hilang hanya forward-fill (ffill) maksimal 2 hari + kolom indikator.
   Dilarang bfill, interpolate dua arah, atau center=True.
4. 4-fold rolling-origin CV dengan jeda (gap) 3 hari sebelum tiap fold validasi.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml


def muat_config(path_cfg: str | Path) -> Dict[str, Any]:
    with Path(path_cfg).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def hash_dataframe(df: pd.DataFrame) -> str:
    h = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()
    return h[:16]


def hash_array(arr: np.ndarray) -> str:
    arr_clean = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=-999999.0)
    return hashlib.sha256(np.round(arr_clean, 6).tobytes()).hexdigest()[:16]


def muat_data_harian_kausal(cfg: Dict[str, Any], include_pda_2014: bool = False) -> pd.DataFrame:
    """
    Memuat data harian Jalur A (merged_MA_PUBDEB_GPM_clean.csv) dan opsional left-join debit 2014
    dari PDA BWS. Reindex kalender harian penuh, TANPA imputasi target, dan hanya ffill <= 2 hari
    pada fitur hujan/muka air (kausal murni).
    """
    folder = Path(cfg["paths"]["folder_data_mentah"])
    df_a = pd.read_csv(folder / cfg["paths"]["file_jalur_a"])
    df_a["tanggal"] = pd.to_datetime(df_a["date"], format="%m/%d/%Y")
    df_a = df_a.rename(columns={
        "discharge_m3s": "debit",
        "water_level_m": "muka_air",
        "gpm_mm": "hujan",
        "gpm_max_cell_mm": "hujan_max_sel",
    }).sort_values("tanggal").drop_duplicates("tanggal")

    if include_pda_2014:
        df_b = pd.read_csv(folder / cfg["paths"]["file_jalur_b"])
        df_b["tanggal"] = pd.to_datetime(df_b["tanggal"], format="mixed")
        df_b = df_b[df_b["tanggal"] >= pd.Timestamp("2013-01-01")].rename(columns={"debit_m3_s": "debit"}).sort_values("tanggal").drop_duplicates("tanggal")
        df_base = pd.merge(
            df_b[["tanggal", "debit"]],
            df_a[["tanggal", "muka_air", "hujan", "hujan_max_sel"]],
            on="tanggal",
            how="left",
        )
    else:
        df_base = df_a[["tanggal", "debit", "muka_air", "hujan", "hujan_max_sel"]].copy()

    idx = pd.date_range(pd.Timestamp("2013-01-01"), pd.Timestamp("2022-12-31"), freq="D")
    df_full = df_base.set_index("tanggal").reindex(idx)
    df_full.index.name = "tanggal"

    # Target (debit) TIDAK diimputasi! Simpan kolom asli `debit_target`
    df_full["debit_target"] = df_full["debit"]

    # Fitur: forward-fill kausal maks 2 hari + indikator
    maks_ff = int(cfg["preprocessing"]["maks_ffill_fitur_hari"])
    for col in ["debit", "hujan", "hujan_max_sel", "muka_air"]:
        was_na = df_full[col].isna()
        df_full[f"{col}_ffill"] = df_full[col].ffill(limit=maks_ff)
        df_full[f"ind_ffill_{col}"] = (was_na & df_full[f"{col}_ffill"].notna()).astype(int)

    return df_full.reset_index()


def hitung_api_kausal(hujan: pd.Series, k: float = 0.85) -> pd.Series:
    vals = hujan.to_numpy(dtype=float)
    out = np.full_like(vals, np.nan)
    run = 0.0
    for i, p in enumerate(vals):
        if np.isnan(p):
            run = 0.0
            out[i] = np.nan
        else:
            run = k * run + p
            out[i] = run
    return pd.Series(out, index=hujan.index)


def bangun_fitur_f2_kausal(
    df_harian: pd.DataFrame,
    jendela: int = 7,
    gpm_shift: int = 0,
    pakai_hujan: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Membangun fitur F2 kausal murni (hanya memakai data <= hari t, tanpa kebocoran masa depan).
    Target Q_t+1..3 berasal dari `debit_target` (tidak diimputasi).
    """
    q_feat = df_harian["debit_ffill"]
    p_feat = df_harian["hujan_ffill"].shift(gpm_shift) if gpm_shift != 0 else df_harian["hujan_ffill"]
    pm_feat = df_harian["hujan_max_sel_ffill"].shift(gpm_shift) if gpm_shift != 0 else df_harian["hujan_max_sel_ffill"]

    cols: Dict[str, Any] = {
        "tanggal": df_harian["tanggal"],
        "debit_t": df_harian["debit_target"],
        "hujan_t": p_feat,
    }
    feats: List[str] = []

    for lg in range(0, jendela):
        k_q = f"Q_lag_{lg}"
        cols[k_q] = q_feat.shift(lg)
        feats.append(k_q)

    cols["dQ_1"] = q_feat - q_feat.shift(1)
    feats.append("dQ_1")
    if jendela >= 3:
        cols["dQ_2"] = q_feat - q_feat.shift(2)
        feats.append("dQ_2")

    for w in (3, 7, 14):
        k_rm = f"Q_roll_mean_{w}"
        cols[k_rm] = q_feat.rolling(w, min_periods=w).mean()
        feats.append(k_rm)

    if pakai_hujan:
        for lg in range(0, jendela):
            kp, kpm = f"P_lag_{lg}", f"Pmax_lag_{lg}"
            cols[kp] = p_feat.shift(lg)
            cols[kpm] = pm_feat.shift(lg)
            feats.extend([kp, kpm])
        cols["API_085"] = hitung_api_kausal(p_feat, 0.85)
        feats.append("API_085")
        for w in (2, 3, 7, 14, 30):
            ks = f"P_sum_{w}"
            cols[ks] = p_feat.rolling(w, min_periods=w).sum()
            feats.append(ks)

    for h in (1, 2, 3):
        cols[f"Q_t+{h}"] = df_harian["debit_target"].shift(-h)

    df_out = pd.DataFrame(cols, index=df_harian.index)
    wajib = feats + ["debit_t", "Q_t+1", "Q_t+2", "Q_t+3"]
    return df_out.dropna(subset=wajib).reset_index(drop=True), feats


def buat_4fold_rolling_origin(df_fitur: pd.DataFrame, cfg: Dict[str, Any]) -> List[Tuple[int, pd.DataFrame, pd.DataFrame]]:
    """4-fold rolling-origin CV sesuai Bagian 6 perintah.md (gap 3 hari sebelum tiap fold validasi)."""
    vcfg = cfg["validasi"]
    gap = int(vcfg["gap_hari"])
    tgl = pd.to_datetime(df_fitur["tanggal"])
    folds = []
    for f in vcfg["folds_cv"]:
        v_start = pd.Timestamp(f["val_awal"])
        v_end = pd.Timestamp(f["val_akhir"])
        tr_end = v_start - pd.Timedelta(days=gap + 1)
        df_tr = df_fitur[tgl <= tr_end].copy()
        df_va = df_fitur[(tgl >= v_start) & (tgl <= v_end)].copy()
        folds.append((int(f["fold"]), df_tr, df_va))
    return folds


def ambil_uji_lama(df_fitur: pd.DataFrame, cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Mengembalikan (df_train_sebelum_uji, df_uji_lama) untuk pelaporan 'uji lama (terkontaminasi seleksi)'."""
    vcfg = cfg["validasi"]
    u_start = pd.Timestamp(vcfg["uji_lama_awal"])
    u_end = pd.Timestamp(vcfg["uji_lama_akhir"])
    gap = int(vcfg["gap_hari"])
    tgl = pd.to_datetime(df_fitur["tanggal"])
    df_tr = df_fitur[tgl <= (u_start - pd.Timedelta(days=gap + 1))].copy()
    df_te = df_fitur[(tgl >= u_start) & (tgl <= u_end)].copy()
    return df_tr, df_te
