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


def _hari_sejak_hujan_lebat(hujan: pd.Series, ambang: float = 10.0) -> pd.Series:
    """Menghitung jumlah hari sejak kejadian hujan >= ambang mm terakhir."""
    vals = hujan.to_numpy(dtype=float)
    out = np.full_like(vals, np.nan)
    cnt = 0.0
    for i, p in enumerate(vals):
        if np.isnan(p):
            cnt = 0.0
            out[i] = np.nan
        elif p >= ambang:
            cnt = 0.0
            out[i] = 0.0
        else:
            cnt += 1.0
            out[i] = cnt
    return pd.Series(out, index=hujan.index)


def bangun_fitur_dan_target(
    df: pd.DataFrame,
    set_fitur: str,
    jendela: int,
    cfg: Dict[str, Any],
    api_decay_k: float | None = None,
    jalur: str = "A",
    oracle_sigma: float | None = None,
    seed_oracle: int = 42,
    df_klim: pd.DataFrame | None = None,
    gpm_shift: int | None = None,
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

    cols: Dict[str, Any] = {
        "tanggal": df["tanggal"],
        "debit_t": df["debit"],
        "hujan_t": df["hujan"] if "hujan" in df.columns else 0.0,
    }

    daftar_fitur: List[str] = []

    # --- F0: Fitur Debit ---
    # Lag 0 (debit hari ini) hingga jendela-1 (total N hari terakhir: t, t-1, ..., t-(N-1))
    for lag in range(0, jendela):
        kol = f"Q_lag_{lag}"
        cols[kol] = df["debit"].shift(lag)
        daftar_fitur.append(kol)

    # Perubahan debit (delta Q)
    cols["dQ_1"] = df["debit"] - df["debit"].shift(1)
    daftar_fitur.append("dQ_1")
    if jendela >= 3:
        cols["dQ_2"] = df["debit"] - df["debit"].shift(2)
        daftar_fitur.append("dQ_2")

    # Rata-rata bergulir debit
    for w in fcfg["jendela_rata_debit"]:
        kol = f"Q_roll_mean_{w}"
        cols[kol] = df["debit"].rolling(window=int(w), min_periods=int(w)).mean()
        daftar_fitur.append(kol)

    # --- F1+: Fitur Hujan (khusus Jalur A) ---
    is_f8_family = set_fitur in {"F8", "F9"}
    is_f6_family = set_fitur in {"F6", "F6_wl", "F6_poly"} or is_f8_family
    pakai_hujan = (set_fitur in {"F1", "F2", "F3", "F4", "F5", "F7"} or is_f6_family) and jalur.upper().startswith("A")
    # Pergeseran hari GPM dari P2 (default 0 untuk E01-E80, +1 untuk E81+)
    p_shift_eff = int(gpm_shift) if gpm_shift is not None else 0
    hujan_eff = df["hujan"].shift(p_shift_eff) if ("hujan" in df.columns and p_shift_eff != 0) else (df["hujan"] if "hujan" in df.columns else pd.Series(0.0, index=df.index))
    hujan_max_eff = df["hujan_max_sel"].shift(p_shift_eff) if ("hujan_max_sel" in df.columns and p_shift_eff != 0) else (df["hujan_max_sel"] if "hujan_max_sel" in df.columns else pd.Series(0.0, index=df.index))

    if pakai_hujan:
        for lag in range(0, jendela):
            kol_p = f"P_lag_{lag}"
            kol_pm = f"Pmax_lag_{lag}"
            cols[kol_p] = hujan_eff.shift(lag)
            cols[kol_pm] = hujan_max_eff.shift(lag)
            daftar_fitur.extend([kol_p, kol_pm])
        if is_f6_family and jendela < 2:
            cols["P_lag_1"] = hujan_eff.shift(1)
            daftar_fitur.append("P_lag_1")

    # --- F2+: API dan Kumulatif Hujan ---
    pakai_api_kum = (set_fitur in {"F2", "F3", "F4", "F5", "F7"} or is_f6_family) and jalur.upper().startswith("A")
    if pakai_api_kum:
        api_ser = hitung_api(hujan_eff, decay_k=k_api)
        cols["API"] = api_ser
        daftar_fitur.append("API")
        for w in fcfg["jendela_kumulatif_hujan"]:
            kol = f"P_sum_{w}"
            cols[kol] = hujan_eff.rolling(window=int(w), min_periods=int(w)).sum()
            daftar_fitur.append(kol)

    # --- F6 Family: Fitur Hidrologi Tambahan ---
    if is_f6_family and jalur.upper().startswith("A"):
        cols["P_log_0"] = np.log1p(np.maximum(hujan_eff, 0.0))
        cols["API_x_P0"] = cols["API"] * hujan_eff
        cols["dQ_lag_1"] = df["debit"].shift(1) - df["debit"].shift(2)
        q_mean_30 = df["debit"].rolling(window=30, min_periods=30).mean()
        cols["Q_rasio_30"] = df["debit"] / np.maximum(q_mean_30, 1e-6)
        cols["Q_min_7"] = df["debit"].rolling(window=7, min_periods=7).min()
        daftar_fitur.extend(["P_log_0", "API_x_P0", "dQ_lag_1", "Q_rasio_30", "Q_min_7"])

    # --- F8 / F9: Anomali Musiman, Persentil, Indikator Hujan, & Ekstrem 7/30 Hari ---
    if is_f8_family and jalur.upper().startswith("A"):
        if df_klim is None:
            raise ValueError("df_klim (tabel klimatologi P3) wajib disediakan untuk fitur F8/F9.")
        klim_map = df_klim.set_index("doy")
        doy_ser = pd.to_datetime(df["tanggal"]).dt.dayofyear
        mu_lq = doy_ser.map(klim_map["mean_log_q"]).to_numpy(dtype=float)
        sd_lq = np.maximum(doy_ser.map(klim_map["std_log_q"]).to_numpy(dtype=float), 1e-6)
        log_q = np.log(np.maximum(df["debit"].to_numpy(dtype=float), 1e-6))
        z_t = (log_q - mu_lq) / sd_lq
        cols["z_t"] = z_t
        cols["mu_lq_t"] = mu_lq
        cols["sd_lq_t"] = sd_lq
        daftar_fitur.append("z_t")

        # Persentil aproksimasi dalam musim (berdasarkan p25, p50, p75, p90, p95 dari P3)
        p25 = doy_ser.map(klim_map["p25_q"]).to_numpy(dtype=float)
        p50 = doy_ser.map(klim_map["p50_q"]).to_numpy(dtype=float)
        p75 = doy_ser.map(klim_map["p75_q"]).to_numpy(dtype=float)
        p90 = doy_ser.map(klim_map["p90_q"]).to_numpy(dtype=float)
        q_arr = df["debit"].to_numpy(dtype=float)
        pers_musim = (
            0.125 * (q_arr <= p25)
            + 0.375 * ((q_arr > p25) & (q_arr <= p50))
            + 0.625 * ((q_arr > p50) & (q_arr <= p75))
            + 0.825 * ((q_arr > p75) & (q_arr <= p90))
            + 0.950 * (q_arr > p90)
        )
        cols["Q_persentil_musim"] = pers_musim
        daftar_fitur.append("Q_persentil_musim")

        # Hujan lag 0..3 terpisah (jika jendela < 4 tambahkan lag yang belum ada)
        for lg in (0, 1, 2, 3):
            kol_lg = f"P_lag_{lg}"
            if kol_lg not in cols:
                cols[kol_lg] = hujan_eff.shift(lg)
                daftar_fitur.append(kol_lg)

        cols["P_rain_days_7"] = (hujan_eff >= 1.0).astype(float).rolling(7, min_periods=7).sum()
        cols["days_since_P10"] = _hari_sejak_hujan_lebat(hujan_eff, ambang=10.0)
        cols["is_P20"] = (hujan_eff >= 20.0).astype(float)
        cols["dlogQ_1"] = np.log(np.maximum(df["debit"], 1e-6)) - np.log(np.maximum(df["debit"].shift(1), 1e-6))
        cols["Q_max_7"] = df["debit"].rolling(7, min_periods=7).max()
        cols["Q_max_30"] = df["debit"].rolling(30, min_periods=30).max()
        cols["Q_min_30"] = df["debit"].rolling(30, min_periods=30).min()
        daftar_fitur.extend(["P_rain_days_7", "days_since_P10", "is_P20", "dlogQ_1", "Q_max_7", "Q_max_30", "Q_min_30"])

        # Simpan parameter klimatologi t+h untuk rekonstruksi target z_selisih
        for h in horizon_list:
            doy_h = (pd.to_datetime(df["tanggal"]) + pd.Timedelta(days=h)).dt.dayofyear
            cols[f"mu_lq_t+{h}"] = doy_h.map(klim_map["mean_log_q"]).to_numpy(dtype=float)
            cols[f"sd_lq_t+{h}"] = np.maximum(doy_h.map(klim_map["std_log_q"]).to_numpy(dtype=float), 1e-6)

    # --- F6_poly: Polinomial derajat 2 pada hujan, API, dQ, Q(t) ---
    if set_fitur == "F6_poly" and jalur.upper().startswith("A"):
        basis_poly = {
            "P0": hujan_eff,
            "API": cols["API"],
            "dQ1": cols["dQ_1"],
            "Q0": df["debit"],
        }
        nama_b = list(basis_poly.keys())
        for i in range(len(nama_b)):
            for j in range(i, len(nama_b)):
                n1, n2 = nama_b[i], nama_b[j]
                k_poly = f"poly_{n1}_{n2}"
                cols[k_poly] = basis_poly[n1] * basis_poly[n2]
                daftar_fitur.append(k_poly)

    # --- F3 / F5 / F6_wl / F9: Muka Air Opsional ---
    if set_fitur in {"F6_wl", "F9"} and "muka_air" in df.columns:
        for lag in (1, 2):
            kol = f"H_lag_{lag}"
            cols[kol] = df["muka_air"].shift(lag)
            daftar_fitur.append(kol)
        if set_fitur == "F9" and "muka_air_hilang" in df.columns:
            cols["muka_air_hilang"] = df["muka_air_hilang"]
            daftar_fitur.append("muka_air_hilang")
    elif set_fitur in {"F3", "F5"} and "muka_air" in df.columns:
        for lag in range(0, min(jendela, 3)):
            kol = f"H_lag_{lag}"
            cols[kol] = df["muka_air"].shift(lag)
            daftar_fitur.append(kol)

    # --- F4 / F5: Fitur Musim (Sin & Cos Hari dalam Tahun) ---
    pakai_musim = set_fitur in {"F4", "F5"}
    if pakai_musim:
        doy = pd.to_datetime(df["tanggal"]).dt.dayofyear.to_numpy(dtype=float)
        cols["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
        cols["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)
        daftar_fitur.extend(["sin_doy", "cos_doy"])

    # --- Mode Oracle (BUKAN OPERASIONAL): Hujan GPM t+1..t+h ---
    if oracle_sigma is not None and jalur.upper() == "A":
        rng = np.random.default_rng(seed_oracle)
        for h in horizon_list:
            kol_or = f"P_oracle_t+{h}"
            p_fut = df["hujan"].shift(-h).to_numpy(dtype=float)
            if oracle_sigma > 0.0:
                eps = rng.normal(0.0, float(oracle_sigma), size=len(p_fut))
                p_fut = np.maximum(p_fut * (1.0 + eps), 0.0)
            cols[kol_or] = p_fut
            daftar_fitur.append(kol_or)

    # --- Target Regresi & Klasifikasi Naik/Tidak Naik ---
    ambang_naik = float(tcfg["ambang_naik_relatif"])
    daftar_target_reg: List[str] = []
    for h in horizon_list:
        kol_q = f"Q_t+{h}"
        kol_naik = f"naik_t+{h}"
        q_future = df["debit"].shift(-h)
        naik_ser = ((q_future - df["debit"]) > (ambang_naik * df["debit"])).astype(float)
        naik_ser = naik_ser.where(~(q_future.isna() | df["debit"].isna()), np.nan)
        cols[kol_q] = q_future
        cols[kol_naik] = naik_ser
        daftar_target_reg.append(kol_q)

    # Gabungkan semua kolom sekaligus agar terhindar dari DataFrame fragmentation
    out = pd.DataFrame(cols, index=df.index)

    # Buang semua baris yang mengandung NaN (awal deret, celah panjang, akhir deret)
    kolom_wajib = daftar_fitur + daftar_target_reg + [f"naik_t+{h}" for h in horizon_list]
    df_model = out.dropna(subset=kolom_wajib).reset_index(drop=True)
    return df_model, daftar_fitur, daftar_target_reg
