"""
Modul metrik hidrologi lengkap & block bootstrap sejajar tanggal (Proyek V2).

Metrik:
- NSE (utama), KGE, RMSE, MAE, PBIAS (%), NSE_log
- Persistence Index (PI = 1 - MSE_model / MSE_persistence)
- Galat puncak (%), POD/FAR/CSI untuk Q >= P90 latih
- Block bootstrap 14 hari x 1000 ulangan sejajar berdasarkan tanggal.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def hitung_nse(obs: np.ndarray, pred: np.ndarray) -> float:
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    denom = float(np.sum((obs - np.mean(obs)) ** 2))
    if denom <= 0.0:
        return float("nan")
    return float(1.0 - np.sum((obs - pred) ** 2) / denom)


def hitung_kge(obs: np.ndarray, pred: np.ndarray) -> float:
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if len(obs) < 2 or np.std(obs) == 0.0 or np.std(pred) == 0.0:
        return float("nan")
    r = float(np.corrcoef(obs, pred)[0, 1])
    alpha = float(np.std(pred) / np.std(obs))
    beta = float(np.mean(pred) / np.mean(obs)) if np.mean(obs) != 0.0 else float("nan")
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def hitung_pi(obs: np.ndarray, pred: np.ndarray, q_t: np.ndarray) -> float:
    """Persistence Index: 1 - MSE_model / MSE_persistence."""
    mse_m = float(np.mean((obs - pred) ** 2))
    mse_p = float(np.mean((obs - q_t) ** 2))
    if mse_p <= 0.0:
        return float("nan")
    return float(1.0 - mse_m / mse_p)


def hitung_pod_far_csi(obs: np.ndarray, pred: np.ndarray, ambang: float) -> Tuple[float, float, float]:
    o_hi = obs >= ambang
    p_hi = pred >= ambang
    hits = int(np.sum(o_hi & p_hi))
    miss = int(np.sum(o_hi & (~p_hi)))
    fa = int(np.sum((~o_hi) & p_hi))
    pod = hits / (hits + miss) if (hits + miss) > 0 else float("nan")
    far = fa / (hits + fa) if (hits + fa) > 0 else float("nan")
    csi = hits / (hits + miss + fa) if (hits + miss + fa) > 0 else float("nan")
    return float(pod), float(far), float(csi)


def evaluasi_horizon(
    obs: np.ndarray,
    pred: np.ndarray,
    q_t: np.ndarray,
    p90_latih: float,
) -> Dict[str, float]:
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    q_t = np.asarray(q_t, dtype=float)
    err = pred - obs
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    pbias = float(100.0 * np.sum(err) / np.sum(obs)) if np.sum(obs) != 0 else float("nan")
    nse = hitung_nse(obs, pred)
    kge = hitung_kge(obs, pred)
    nse_log = hitung_nse(np.log(np.maximum(obs, 1e-6)), np.log(np.maximum(pred, 1e-6)))
    pi = hitung_pi(obs, pred, q_t)
    galat_puncak = float(100.0 * (np.max(pred) - np.max(obs)) / np.max(obs)) if np.max(obs) > 0 else float("nan")
    pod, far, csi = hitung_pod_far_csi(obs, pred, p90_latih)
    return {
        "NSE": nse,
        "KGE": kge,
        "RMSE": rmse,
        "MAE": mae,
        "PBIAS": pbias,
        "NSE_log": nse_log,
        "PI": pi,
        "galat_puncak_persen": galat_puncak,
        "POD_p90": pod,
        "FAR_p90": far,
        "CSI_p90": csi,
    }


def block_bootstrap_sejajar_tanggal(
    df_eval: pd.DataFrame,
    col_obs: str = "obs",
    col_pred: str = "pred",
    col_ref: Optional[str] = None,
    block_hari: int = 14,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Block bootstrap 14 hari x 1000 ulangan dengan indeks obs dan pred disejajarkan
    berdasarkan tanggal (memperbaiki bug ketidaksejajaran indeks seperti pada E100).
    """
    df_s = df_eval.sort_values("tanggal").dropna(subset=[col_obs, col_pred]).reset_index(drop=True)
    obs = df_s[col_obs].to_numpy(dtype=float)
    pred = df_s[col_pred].to_numpy(dtype=float)
    ref = df_s[col_ref].to_numpy(dtype=float) if (col_ref and col_ref in df_s.columns) else None

    n = len(obs)
    if n < block_hari:
        return {"NSE_titik": hitung_nse(obs, pred), "NSE_boot_mean": float("nan"), "CI95_lo": float("nan"), "CI95_hi": float("nan")}

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_hari))
    max_start = n - block_hari
    nse_b, diff_b = [], []

    for _ in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_hari) for s in starts])[:n]
        nb = hitung_nse(obs[idx], pred[idx])
        nse_b.append(nb)
        if ref is not None:
            diff_b.append(nb - hitung_nse(obs[idx], ref[idx]))

    out = {
        "n_sejajar": n,
        "NSE_titik": hitung_nse(obs, pred),
        "NSE_boot_mean": float(np.nanmean(nse_b)),
        "CI95_lo": float(np.nanpercentile(nse_b, 2.5)),
        "CI95_hi": float(np.nanpercentile(nse_b, 97.5)),
    }
    if diff_b:
        out["dNSE_mean"] = float(np.nanmean(diff_b))
        out["dNSE_CI95_lo"] = float(np.nanpercentile(diff_b, 2.5))
        out["dNSE_CI95_hi"] = float(np.nanpercentile(diff_b, 97.5))
        out["nyata_berbeda"] = bool(out["dNSE_CI95_lo"] > 0.0 or out["dNSE_CI95_hi"] < 0.0)
    return out
