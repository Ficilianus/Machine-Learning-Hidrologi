"""
Uji kebocoran otomatis wajib (Aturan Anti-Kebocoran No. 7).

Prinsip:
- Ubah SEMUA data setelah tanggal t_uji menjadi nilai acak ekstrem.
- Jalankan ulang fungsi pembuatan fitur/prediksi pada tanggal t_uji.
- Fitur dan prediksi pada t_uji HARUS 100% identik (selisih absolut maksimum == 0.0).
- Jika gagal, eksperimen dibatalkan!
"""

from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np
import pandas as pd


def uji_kebocoran_kausal(
    df_harian: pd.DataFrame,
    fn_bangun_fitur: Callable[[pd.DataFrame], Tuple[pd.DataFrame, List[str]]],
    tanggal_uji: str = "2020-06-15",
    seed: int = 999,
) -> Tuple[bool, float, str]:
    """
    Menguji apakah `fn_bangun_fitur` bebas kebocoran masa depan pada `tanggal_uji`.
    Mengembalikan (lulus_bool, max_abs_diff, pesan).
    """
    t_cut = pd.Timestamp(tanggal_uji)
    f_asli, cols = fn_bangun_fitur(df_harian.copy())

    # Acak semua baris numerik setelah tanggal_uji
    rng = np.random.default_rng(seed)
    df_acak = df_harian.copy()
    mask_masa_depan = pd.to_datetime(df_acak["tanggal"]) > t_cut
    for col in df_acak.columns:
        if col != "tanggal" and pd.api.types.is_numeric_dtype(df_acak[col]):
            df_acak[col] = df_acak[col].astype(float)
            df_acak.loc[mask_masa_depan, col] = rng.uniform(500.0, 5000.0, size=int(mask_masa_depan.sum()))

    f_acak, _ = fn_bangun_fitur(df_acak)

    # Bandingkan fitur pada semua tanggal <= tanggal_uji
    sub_asli = f_asli[pd.to_datetime(f_asli["tanggal"]) <= t_cut].sort_values("tanggal")
    sub_acak = f_acak[pd.to_datetime(f_acak["tanggal"]) <= t_cut].sort_values("tanggal")

    irisan = pd.merge(
        sub_asli[["tanggal"] + cols],
        sub_acak[["tanggal"] + cols],
        on="tanggal",
        suffixes=("_a", "_b"),
    )
    if len(irisan) == 0:
        return False, float("nan"), "GAGAL: Tidak ada tanggal beririsan <= tanggal_uji."

    max_diff = 0.0
    kolom_bocor = []
    for c in cols:
        va = irisan[f"{c}_a"].to_numpy(dtype=float)
        vb = irisan[f"{c}_b"].to_numpy(dtype=float)
        mask_ok = ~(np.isnan(va) & np.isnan(vb))
        if mask_ok.any():
            d = float(np.nanmax(np.abs(va[mask_ok] - vb[mask_ok])))
            if np.isnan(d) or d > 1e-12:
                kolom_bocor.append((c, d))
            if not np.isnan(d):
                max_diff = max(max_diff, d)

    if kolom_bocor:
        return False, max_diff, f"GAGAL KEBOCORAN pada kolom: {kolom_bocor[:5]}"
    return True, max_diff, f"LULUS (0 kebocoran pada {len(irisan)} hari <= {tanggal_uji}, max_diff={max_diff:.2e})"
