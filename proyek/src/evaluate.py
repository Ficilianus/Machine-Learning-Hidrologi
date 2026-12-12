"""
Modul evaluasi metrik hidrologi & klasifikasi, serta pembuatan grafik diagnostik.

Metrik Regresi:
- NSE (Nash-Sutcliffe Efficiency), KGE (Kling-Gupta Efficiency)
- RMSE, MAE, PBIAS (%), NSE pada log(Q)
- Galat debit puncak (%), galat waktu puncak (hari)

Metrik Klasifikasi:
- Naik / Tidak Naik: Accuracy, Precision, Recall, F1
- Kejadian Debit Tinggi (>= persentil latih 90/95): POD, FAR, CSI
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def hitung_nse(obs: np.ndarray, pred: np.ndarray) -> float:
    denom = np.sum((obs - np.mean(obs)) ** 2)
    if denom == 0:
        return float("nan")
    return float(1.0 - np.sum((obs - pred) ** 2) / denom)


def hitung_kge(obs: np.ndarray, pred: np.ndarray) -> float:
    if len(obs) < 2 or np.std(obs) == 0 or np.std(pred) == 0:
        return float("nan")
    r = np.corrcoef(obs, pred)[0, 1]
    alpha = np.std(pred) / np.std(obs)
    beta = np.mean(pred) / np.mean(obs) if np.mean(obs) != 0 else np.nan
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def hitung_metrik_regresi(obs: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """Menghitung seluruh metrik regresi hidrologi untuk satu horizon."""
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - obs
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    pbias = float(100.0 * np.sum(err) / np.sum(obs)) if np.sum(obs) != 0 else float("nan")
    nse = hitung_nse(obs, pred)
    kge = hitung_kge(obs, pred)

    # NSE pada log(Q) dengan penjagaan nilai positif
    eps = 1e-6
    nse_log = hitung_nse(np.log(np.maximum(obs, eps)), np.log(np.maximum(pred, eps)))

    # Galat debit puncak (%) dan galat waktu puncak (hari)
    idx_obs_max = int(np.argmax(obs))
    idx_pred_max = int(np.argmax(pred))
    galat_puncak_persen = float(100.0 * (pred[idx_pred_max] - obs[idx_obs_max]) / obs[idx_obs_max]) if obs[idx_obs_max] != 0 else float("nan")
    galat_waktu_puncak_hari = int(idx_pred_max - idx_obs_max)

    return {
        "NSE": nse,
        "KGE": kge,
        "RMSE": rmse,
        "MAE": mae,
        "PBIAS": pbias,
        "NSE_log": nse_log,
        "galat_puncak_persen": galat_puncak_persen,
        "galat_waktu_puncak_hari": float(galat_waktu_puncak_hari),
    }


def hitung_metrik_klasifikasi_naik(
    q_t: np.ndarray,
    obs_future: np.ndarray,
    pred_future: np.ndarray,
    ambang_relatif: float = 0.05,
) -> Dict[str, float]:
    """Menghitung Accuracy, Precision, Recall, dan F1 untuk status 'naik' vs 'tidak naik'."""
    y_true = ((obs_future - q_t) > (ambang_relatif * q_t)).astype(int)
    y_pred = ((pred_future - q_t) > (ambang_relatif * q_t)).astype(int)
    return {
        "Acc_naik": float(accuracy_score(y_true, y_pred)),
        "Prec_naik": float(precision_score(y_true, y_pred, zero_division=0)),
        "Rec_naik": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1_naik": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def hitung_pod_far_csi(obs: np.ndarray, pred: np.ndarray, ambang_debit_tinggi: float) -> Dict[str, float]:
    """Menghitung POD, FAR, dan CSI untuk kejadian debit tinggi (>= ambang persentil latih)."""
    obs_hi = obs >= ambang_debit_tinggi
    pred_hi = pred >= ambang_debit_tinggi
    hits = int(np.sum(obs_hi & pred_hi))
    misses = int(np.sum(obs_hi & (~pred_hi)))
    false_alarms = int(np.sum((~obs_hi) & pred_hi))

    pod = hits / (hits + misses) if (hits + misses) > 0 else float("nan")
    far = false_alarms / (hits + false_alarms) if (hits + false_alarms) > 0 else float("nan")
    csi = hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) > 0 else float("nan")
    return {"POD": float(pod), "FAR": float(far), "CSI": float(csi)}


def hitung_skill_score(obs: np.ndarray, pred: np.ndarray, ref: np.ndarray) -> float:
    """Menghitung Skill Score SS = 1 - MSE_model / MSE_referensi."""
    mse_m = float(np.mean((obs - pred) ** 2))
    mse_r = float(np.mean((obs - ref) ** 2))
    if mse_r == 0.0:
        return float("nan")
    return float(1.0 - mse_m / mse_r)


def evaluasi_lengkap(
    tanggal: pd.Series,
    q_t: np.ndarray,
    hujan_t: np.ndarray,
    y_obs: np.ndarray,
    y_pred: np.ndarray,
    horizon_list: List[int],
    ambang_naik: float,
    ambang_hujan_mm: float,
    ambang_p90: float,
    ambang_p95: float,
    y_klim: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Mengevaluasi prediksi multi-horizon (+1, +2, +3) secara keseluruhan
    serta terpisah untuk hari berhujan vs tidak berhujan.
    """
    hasil: Dict[str, float] = {}
    mask_hujan = hujan_t >= ambang_hujan_mm
    mask_kering = ~mask_hujan

    for idx, h in enumerate(horizon_list):
        obs_h = y_obs[:, idx]
        pred_h = y_pred[:, idx]

        m_reg = hitung_metrik_regresi(obs_h, pred_h)
        m_naik = hitung_metrik_klasifikasi_naik(q_t, obs_h, pred_h, ambang_naik)
        m_p90 = hitung_pod_far_csi(obs_h, pred_h, ambang_p90)
        m_p95 = hitung_pod_far_csi(obs_h, pred_h, ambang_p95)

        for k, v in m_reg.items():
            hasil[f"{k}_h{h}"] = v
        for k, v in m_naik.items():
            hasil[f"{k}_h{h}"] = v
        for k, v in m_p90.items():
            hasil[f"{k}_p90_h{h}"] = v
        for k, v in m_p95.items():
            hasil[f"{k}_p95_h{h}"] = v

        # Skill score terhadap persistence dan klimatologi musiman
        hasil[f"SS_pers_h{h}"] = hitung_skill_score(obs_h, pred_h, q_t)
        if y_klim is not None:
            hasil[f"SS_klim_h{h}"] = hitung_skill_score(obs_h, pred_h, y_klim[:, idx])

        # Pemisahan hari berhujan vs tidak berhujan
        if mask_hujan.any():
            hasil[f"NSE_hujan_h{h}"] = hitung_nse(obs_h[mask_hujan], pred_h[mask_hujan])
            hasil[f"RMSE_hujan_h{h}"] = float(np.sqrt(np.mean((pred_h[mask_hujan] - obs_h[mask_hujan]) ** 2)))
        if mask_kering.any():
            hasil[f"NSE_kering_h{h}"] = hitung_nse(obs_h[mask_kering], pred_h[mask_kering])
            hasil[f"RMSE_kering_h{h}"] = float(np.sqrt(np.mean((pred_h[mask_kering] - obs_h[mask_kering]) ** 2)))

    return hasil


def buat_grafik_diagnostik(
    exp_id: str,
    tanggal: pd.Series,
    y_obs: np.ndarray,
    y_pred: np.ndarray,
    folder_plots: str | Path,
    nama_fitur: Optional[List[str]] = None,
    kepentingan_fitur: Optional[np.ndarray] = None,
) -> None:
    """Membuat grafik observasi vs prediksi, scatter, residual, dan kepentingan fitur (horizon +1)."""
    out_dir = Path(folder_plots)
    out_dir.mkdir(parents=True, exist_ok=True)
    tgl = pd.to_datetime(tanggal)
    obs = y_obs[:, 0]
    pred = y_pred[:, 0]
    res = pred - obs

    # 1. Deret waktu Observasi vs Prediksi (+1 hari)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(tgl, obs, label="Observasi", linewidth=1.2)
    ax.plot(tgl, pred, label="Prediksi (+1 hari)", linewidth=1.0, alpha=0.85)
    ax.set_title(f"[{exp_id}] Observasi vs Prediksi Debit Harian (+1 Hari)")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Debit (m3/s)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"{exp_id}_timeseries_h1.png", dpi=150)
    plt.close(fig)

    # 2. Scatter & Residual
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    batas = max(float(np.max(obs)), float(np.max(pred)))
    axes[0].scatter(obs, pred, s=10, alpha=0.5)
    axes[0].plot([0, batas], [0, batas], "r--", linewidth=1)
    axes[0].set_title(f"[{exp_id}] Scatter Observasi vs Prediksi (+1)")
    axes[0].set_xlabel("Observasi (m3/s)")
    axes[0].set_ylabel("Prediksi (m3/s)")
    axes[0].grid(alpha=0.3)

    axes[1].scatter(pred, res, s=10, alpha=0.5)
    axes[1].axhline(0, color="r", linestyle="--", linewidth=1)
    axes[1].set_title(f"[{exp_id}] Residual (Prediksi - Observasi)")
    axes[1].set_xlabel("Prediksi (m3/s)")
    axes[1].set_ylabel("Residual (m3/s)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"{exp_id}_scatter_residual_h1.png", dpi=150)
    plt.close(fig)

    # 3. Kepentingan Fitur (bila tersedia)
    if nama_fitur is not None and kepentingan_fitur is not None and len(nama_fitur) == len(kepentingan_fitur):
        idx_top = np.argsort(kepentingan_fitur)[-15:]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh([nama_fitur[i] for i in idx_top], kepentingan_fitur[idx_top])
        ax.set_title(f"[{exp_id}] 15 Fitur Terpenting")
        ax.set_xlabel("Kepentingan")
        fig.tight_layout()
        fig.savefig(out_dir / f"{exp_id}_feature_importance.png", dpi=150)
        plt.close(fig)


def block_bootstrap_nse(
    obs: np.ndarray,
    pred: np.ndarray,
    pred_pers: Optional[np.ndarray] = None,
    block_size: int = 14,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Menghitung interval kepercayaan 95% (persentil 2.5 - 97.5) untuk NSE
    dan selisih NSE terhadap persistence menggunakan moving-block bootstrap.
    """
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    n = len(obs)
    if n < block_size:
        return {"NSE_ci_lo": float("nan"), "NSE_ci_hi": float("nan"), "dNSE_pers_ci_lo": float("nan"), "dNSE_pers_ci_hi": float("nan")}

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    max_start = n - block_size
    nse_vals = []
    dnse_vals = []

    for _ in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        nse_b = hitung_nse(obs[idx], pred[idx])
        nse_vals.append(nse_b)
        if pred_pers is not None:
            nse_p = hitung_nse(obs[idx], pred_pers[idx])
            dnse_vals.append(nse_b - nse_p)

    out = {
        "NSE_boot_mean": float(np.nanmean(nse_vals)),
        "NSE_ci_lo": float(np.nanpercentile(nse_vals, 2.5)),
        "NSE_ci_hi": float(np.nanpercentile(nse_vals, 97.5)),
    }
    if dnse_vals:
        out["dNSE_pers_mean"] = float(np.nanmean(dnse_vals))
        out["dNSE_pers_ci_lo"] = float(np.nanpercentile(dnse_vals, 2.5))
        out["dNSE_pers_ci_hi"] = float(np.nanpercentile(dnse_vals, 97.5))
    return out


def evaluasi_bersyarat_dan_musim(
    tanggal: pd.Series,
    obs: np.ndarray,
    pred: np.ndarray,
    ambang_p75: float,
    bulan_hujan: List[int],
) -> Dict[str, Any]:
    """Menghitung NSE/RMSE bersyarat Q > P75 serta rincian per tahun dan per musim."""
    tgl = pd.to_datetime(tanggal)
    mask_p75 = obs > ambang_p75
    nse_p75 = hitung_nse(obs[mask_p75], pred[mask_p75]) if mask_p75.any() else float("nan")
    rmse_p75 = float(np.sqrt(np.mean((pred[mask_p75] - obs[mask_p75]) ** 2))) if mask_p75.any() else float("nan")

    mask_hujan = tgl.dt.month.isin(bulan_hujan).to_numpy()
    mask_kemarau = ~mask_hujan

    per_tahun = {}
    for yr in sorted(tgl.dt.year.unique()):
        m_y = (tgl.dt.year == yr).to_numpy()
        if m_y.sum() >= 10:
            per_tahun[int(yr)] = {
                "NSE": round(hitung_nse(obs[m_y], pred[m_y]), 4),
                "RMSE": round(float(np.sqrt(np.mean((pred[m_y] - obs[m_y]) ** 2))), 2),
            }

    return {
        "NSE_QgtP75": nse_p75,
        "RMSE_QgtP75": rmse_p75,
        "NSE_musim_hujan": hitung_nse(obs[mask_hujan], pred[mask_hujan]) if mask_hujan.any() else float("nan"),
        "RMSE_musim_hujan": float(np.sqrt(np.mean((pred[mask_hujan] - obs[mask_hujan]) ** 2))) if mask_hujan.any() else float("nan"),
        "NSE_musim_kemarau": hitung_nse(obs[mask_kemarau], pred[mask_kemarau]) if mask_kemarau.any() else float("nan"),
        "RMSE_musim_kemarau": float(np.sqrt(np.mean((pred[mask_kemarau] - obs[mask_kemarau]) ** 2))) if mask_kemarau.any() else float("nan"),
        "per_tahun": per_tahun,
    }
