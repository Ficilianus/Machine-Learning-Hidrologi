"""
Modul rekayasa fitur hidrologi dan pembuatan target regresi & klasifikasi.

Set Fitur:
- F0: Debit saja (lag Q 1..N, delta Q, rolling mean Q)
- F1: F0 + Hujan (gpm_mm lag 0..N, gpm_max_cell_mm lag 0..N)
- F2: F1 + Indeks Hujan Antecedent (API) & kumulatif hujan (2, 3, 7, 14, 30 hari)
- F3: F2 + Tinggi muka air (water_level_m lag 0..N) [opsional, waspada kolinearitas]
- F4: F2 + Fitur musim (sin & cos hari dalam tahun) [tanpa muka air]
- F5: F2 + Tinggi muka air + Fitur musim (lengkap)
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


def hitung_api(hujan: pd.Series, decay_k: float = 0.85) -> pd.Series:
    """
    Menghitung Antecedent Precipitation Index (API) secara rekursif:
    API(t) = k * API(t-1) + P(t).
    Jika P(t) adalah NaN (celah panjang), API di-reset ke 0 setelah celah lalu menghasilkan NaN pada titik celah.
    """
    nilai = hujan.to_numpy(dtype=float)
    api = np.full_like(nilai, np.nan)
    berjalan = 0.0
    for i, p in enumerate(nilai):
        if np.isnan(p):
            berjalan = 0.0
            api[i] = np.nan
        else:
            berjalan = decay_k * berjalan + p
            api[i] = berjalan
    return pd.Series(api, index=hujan.index)


def bangun_fitur_dan_target(
    df: pd.DataFrame,
    set_fitur: str,
    jendela: int,
    cfg: Dict[str, Any],
    api_decay_k: float | None = None,
    jalur: str = "A",
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Membangun DataFrame lengkap berisi fitur (X) dan target (Y) tanpa kebocoran masa depan.
    Baris yang memiliki NaN pada fitur atau target (misalnya akibat celah panjang >2 hari)
    otomatis dibuang.

    Mengembalikan:
    - df_model: DataFrame siap latih/uji (termasuk kolom tanggal, debit_t, hujan_t, fitur, target)
    - daftar_fitur: daftar nama kolom fitur
    - daftar_target_reg: daftar nama kolom target regresi ['Q_t+1', 'Q_t+2', 'Q_t+3']
    """
    fcfg = cfg["fitur"]
    tcfg = cfg["target"]
    horizon_list: List[int] = [int(h) for h in fcfg["horizon"]]
    k_api = float(api_decay_k if api_decay_k is not None else fcfg["api_decay_k"])

    out = pd.DataFrame(index=df.index)
    out["tanggal"] = df["tanggal"]
    out["debit_t"] = df["debit"]
    out["hujan_t"] = df["hujan"] if "hujan" in df.columns else 0.0

    daftar_fitur: List[str] = []

    # --- F0: Fitur Debit ---
    # Lag 0 (debit hari ini) hingga jendela-1 (total N hari terakhir: t, t-1, ..., t-(N-1))
    for lag in range(0, jendela):
        kol = f"Q_lag_{lag}"
        out[kol] = df["debit"].shift(lag)
        daftar_fitur.append(kol)

    # Perubahan debit (delta Q)
    out["dQ_1"] = df["debit"] - df["debit"].shift(1)
    daftar_fitur.append("dQ_1")
    if jendela >= 3:
        out["dQ_2"] = df["debit"] - df["debit"].shift(2)
        daftar_fitur.append("dQ_2")

    # Rata-rata bergulir debit
    for w in fcfg["jendela_rata_debit"]:
        kol = f"Q_roll_mean_{w}"
        out[kol] = df["debit"].rolling(window=int(w), min_periods=int(w)).mean()
        daftar_fitur.append(kol)

    # --- F1+: Fitur Hujan (khusus Jalur A) ---
    pakai_hujan = set_fitur in {"F1", "F2", "F3", "F4", "F5"} and jalur.upper() == "A"
    if pakai_hujan:
        for lag in range(0, jendela):
            kol_p = f"P_lag_{lag}"
            kol_pm = f"Pmax_lag_{lag}"
            out[kol_p] = df["hujan"].shift(lag)
            out[kol_pm] = df["hujan_max_sel"].shift(lag)
            daftar_fitur.extend([kol_p, kol_pm])

    # --- F2+: API dan Kumulatif Hujan ---
    pakai_api_kum = set_fitur in {"F2", "F3", "F4", "F5"} and jalur.upper() == "A"
    if pakai_api_kum:
        out["API"] = hitung_api(df["hujan"], decay_k=k_api)
        daftar_fitur.append("API")
        for w in fcfg["jendela_kumulatif_hujan"]:
            kol = f"P_sum_{w}"
            out[kol] = df["hujan"].rolling(window=int(w), min_periods=int(w)).sum()
            daftar_fitur.append(kol)

    # --- F3 / F5: Muka Air Opsional ---
    pakai_muka_air = set_fitur in {"F3", "F5"} and "muka_air" in df.columns
    if pakai_muka_air:
        for lag in range(0, min(jendela, 3)):
            kol = f"H_lag_{lag}"
            out[kol] = df["muka_air"].shift(lag)
            daftar_fitur.append(kol)

    # --- F4 / F5: Fitur Musim (Sin & Cos Hari dalam Tahun) ---
    pakai_musim = set_fitur in {"F4", "F5"}
    if pakai_musim:
        doy = pd.to_datetime(df["tanggal"]).dt.dayofyear.to_numpy(dtype=float)
        out["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
        out["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)
        daftar_fitur.extend(["sin_doy", "cos_doy"])

    # --- Target Regresi & Klasifikasi Naik/Tidak Naik ---
    ambang_naik = float(tcfg["ambang_naik_relatif"])
    daftar_target_reg: List[str] = []
    for h in horizon_list:
        kol_q = f"Q_t+{h}"
        kol_naik = f"naik_t+{h}"
        q_future = df["debit"].shift(-h)
        out[kol_q] = q_future
        out[kol_naik] = ((q_future - df["debit"]) > (ambang_naik * df["debit"])).astype(float)
        # Pertahankan NaN bila q_future atau debit adalah NaN
        out.loc[q_future.isna() | df["debit"].isna(), kol_naik] = np.nan
        daftar_target_reg.append(kol_q)

    # Buang semua baris yang mengandung NaN (awal deret, celah panjang, akhir deret)
    kolom_wajib = daftar_fitur + daftar_target_reg + [f"naik_t+{h}" for h in horizon_list]
    df_model = out.dropna(subset=kolom_wajib).reset_index(drop=True)
    return df_model, daftar_fitur, daftar_target_reg
