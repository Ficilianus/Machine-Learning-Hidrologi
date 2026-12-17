"""
jalankan_eksperimen_seasonal.py
===============================
Pipeline lengkap Prediksi Musiman Debit Citarum-Nanjung (Horizon 3 Bulan & 1 Tahun)
Seri eksperimen: SEAS_01 .. SEAS_15 + Ablasi + Kurva Horizon 1..12 + LOYO + Sensitivitas.

Aturan ketat (perintah.md):
  - Tidak mengubah EXP_part maupun results/beku_holdout/
  - Uji anti-kebocoran otomatis di awal (acak data > T -> selisih prediksi = 0)
  - 5-Fold Rolling-Origin berbasis TAHUN (uji 2018..2022) + gap 3 bulan
  - LOYO tambahan dengan gap 3 bulan di kedua sisi
  - Klimatologi, tercile, scaler, seleksi fitur (<=12), dan tuning HP strictly di dalam fold latih
  - Block bootstrap per tahun (1000x) untuk CI 95% vs klimatologi + koreksi Holm
  - Mencatat progress.log, status.json, registry_seasonal.csv, trials_seasonal.csv, history/
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, QuantileRegressor, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT_V2 = Path(r"D:\7. Machine Learning Hidrologi\proyek_v2")
sys.path.insert(0, str(ROOT_V2 / "src" / "seasonal"))
from dataset_dan_fitur_seasonal import bangun_dataset_bulanan, buat_fitur_kausal_dalam_fold

OUT_SEAS = ROOT_V2 / "results" / "seasonal"
DIR_TAB = OUT_SEAS / "tabel"
DIR_HIST = OUT_SEAS / "history"
DIR_PRED = OUT_SEAS / "pred"
for d in (OUT_SEAS, DIR_TAB, DIR_HIST, DIR_PRED):
    d.mkdir(parents=True, exist_ok=True)

PROG_LOG = OUT_SEAS / "progress.log"
STATUS_JSON = OUT_SEAS / "status.json"
REG_CSV = OUT_SEAS / "registry_seasonal.csv"
TRIALS_CSV = OUT_SEAS / "trials_seasonal.csv"

SEED = 42
TEST_YEARS_RO = [2018, 2019, 2020, 2021, 2022]
ALL_YEARS_LOYO = [2013, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022]
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def log_prog(msg: str, status_obj: Dict | None = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with PROG_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    if status_obj is not None:
        status_obj["updated_at"] = ts
        STATUS_JSON.write_text(json.dumps(status_obj, indent=2), encoding="utf-8")


def hash_cfg(obj: Dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# 1. Metrik Regresi, Probabilistik (CRPS/CRPSS), Tercile (Acc/HSS/RPSS) & Bootstrap
# ---------------------------------------------------------------------------
def metrik_regresi(y: np.ndarray, p: np.ndarray, p_klim: np.ndarray) -> Dict[str, float]:
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(p_klim)
    y, p, pk = y[ok], p[ok], p_klim[ok]
    if len(y) < 3:
        return {"n": len(y), "MAE": np.nan, "RMSE": np.nan, "KGE": np.nan, "SS_klim": np.nan, "NSE_bulanan": np.nan}
    mae = float(np.mean(np.abs(p - y)))
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    mse_m = float(np.mean((p - y) ** 2))
    mse_k = float(np.mean((pk - y) ** 2))
    ss_klim = float(1.0 - mse_m / mse_k) if mse_k > 0 else np.nan
    denom_nse = float(np.sum((y - np.mean(y)) ** 2))
    nse_b = float(1.0 - np.sum((y - p) ** 2) / denom_nse) if denom_nse > 0 else np.nan
    r = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 and np.std(y) > 0 else 0.0
    alpha = float(np.std(p, ddof=1) / np.std(y, ddof=1)) if np.std(y, ddof=1) > 0 else np.nan
    beta = float(np.mean(p) / np.mean(y)) if np.mean(y) != 0 else np.nan
    kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    return {"n": int(len(y)), "MAE": mae, "RMSE": rmse, "KGE": kge, "SS_klim": ss_klim, "NSE_bulanan": nse_b}


def crps_dari_kuantil(y: np.ndarray, q_preds: np.ndarray, taus: List[float]) -> np.ndarray:
    """Aproksimasi CRPS via pinball loss terintegrasi atas grid kuantil."""
    # CRPS ≈ 2 * integral_0^1 pinball_tau(y, q_tau) d_tau
    taus_arr = np.asarray(taus, dtype=float)
    losses = np.zeros((len(y), len(taus_arr)), dtype=float)
    for j, tau in enumerate(taus_arr):
        e = y - q_preds[:, j]
        losses[:, j] = np.maximum(tau * e, (tau - 1.0) * e)
    return 2.0 * np.trapz(losses, taus_arr, axis=1)


def crps_dari_sampel(y: np.ndarray, ens: np.ndarray) -> np.ndarray:
    """CRPS eksak dari ansambel empiris (bentuk sampel n x M)."""
    # CRPS(F, y) = E|X - y| - 0.5 * E|X - X'|
    term1 = np.mean(np.abs(ens - y[:, None]), axis=1)
    # Sort tiap baris untuk hitung E|X - X'| dalam O(M log M)
    s = np.sort(ens, axis=1)
    M = s.shape[1]
    coef = (2 * np.arange(M) - M + 1)
    term2 = np.sum(s * coef[None, :], axis=1) / (M * M)
    return term1 - term2


def metrik_tercile(y_cls: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """Akurasi, Heidke Skill Score (HSS), dan Ranked Probability Skill Score (RPSS) vs klimatologi (1/3, 1/3, 1/3)."""
    y_cls = np.asarray(y_cls, dtype=int)
    p_cls = np.argmax(probs, axis=1)
    acc = float(np.mean(p_cls == y_cls))
    cm = confusion_matrix(y_cls, p_cls, labels=[0, 1, 2])
    N = cm.sum()
    correct = np.trace(cm)
    expected = np.sum(cm.sum(axis=0) * cm.sum(axis=1)) / max(N, 1)
    hss = float((correct - expected) / (N - expected)) if (N - expected) > 0 else 0.0

    # RPS & RPSS terhadap klimatologi (1/3, 1/3, 1/3)
    onehot = np.eye(3)[y_cls]
    cdf_p = np.cumsum(probs, axis=1)[:, :2]
    cdf_o = np.cumsum(onehot, axis=1)[:, :2]
    rps_m = np.mean(np.sum((cdf_p - cdf_o) ** 2, axis=1))
    klim_p = np.full_like(probs, 1.0 / 3.0)
    cdf_k = np.cumsum(klim_p, axis=1)[:, :2]
    rps_k = np.mean(np.sum((cdf_k - cdf_o) ** 2, axis=1))
    rpss = float(1.0 - rps_m / rps_k) if rps_k > 0 else np.nan
    return {"n": int(N), "Acc": acc, "HSS": hss, "RPSS": rpss, "cm": cm.tolist()}


def block_bootstrap_ci_ss(
    y: np.ndarray,
    p: np.ndarray,
    pk: np.ndarray,
    years: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Block bootstrap per tahun (1000x) untuk CI 95% SS_klim dan p-value satu sisi (SS > 0)."""
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(pk)
    y, p, pk, yr = y[ok], p[ok], pk[ok], years[ok]
    uniq_yr = np.unique(yr)
    if len(uniq_yr) < 2:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx_by_yr = [np.where(yr == u)[0] for u in uniq_yr]
    ss_vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq_yr), size=len(uniq_yr))
        idx = np.concatenate([idx_by_yr[k] for k in pick])
        mse_m = np.mean((p[idx] - y[idx]) ** 2)
        mse_k = np.mean((pk[idx] - y[idx]) ** 2)
        if mse_k > 0:
            ss_vals.append(1.0 - mse_m / mse_k)
    arr = np.asarray(ss_vals)
    lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    # p-value dua sisi / satu sisi terhadap H0: SS <= 0
    pval = float(np.mean(arr <= 0.0))
    return lo, hi, pval


def koreksi_holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        pv = pvals[idx]
        if not np.isfinite(pv):
            adj[idx] = np.nan
        else:
            val = min(1.0, pv * (m - rank))
            val = max(prev, val)
            adj[idx] = val
            prev = val
    return adj.tolist()


# ---------------------------------------------------------------------------
# 2. Pembangun Target Tugas (T3_m1, T3_m2, T3_m3, T3_musiman, T12_tahunan, Musim)
# ---------------------------------------------------------------------------
def bangun_target_tugas(df_m: pd.DataFrame, nama_tugas: str) -> Tuple[pd.Series, pd.Series, int]:
    """
    Mengembalikan:
      - y_target: nilai Q_mean target untuk setiap baris terbit T = akhir bulan m
      - target_end_ym: bulan terakhir yang masuk dalam target (untuk anti-bocor gap 3 bulan)
      - horizon_bln: panjang horizon maksimum dalam bulan
    """
    q = df_m["Q_mean"]
    ym = df_m["ym"]
    if nama_tugas.startswith("H_"):
        h = int(nama_tugas.split("_")[1])
        return q.shift(-h), ym.shift(-h), h
    if nama_tugas == "T3_m1":
        return q.shift(-1), ym.shift(-1), 1
    if nama_tugas == "T3_m2":
        return q.shift(-2), ym.shift(-2), 2
    if nama_tugas == "T3_m3":
        return q.shift(-3), ym.shift(-3), 3
    if nama_tugas == "T3_musiman":
        # Rata-rata m+1..m+3 (hanya jika ketiganya valid, tanpa imputasi)
        mat = pd.concat([q.shift(-1), q.shift(-2), q.shift(-3)], axis=1)
        y = mat.mean(axis=1, skipna=False)
        return y, ym.shift(-3), 3
    if nama_tugas == "T12_tahunan":
        mat = pd.concat([q.shift(-h) for h in range(1, 13)], axis=1)
        y = mat.mean(axis=1, skipna=False)
        return y, ym.shift(-12), 12
    if nama_tugas == "T_musim_hujan":
        # Diterbitkan akhir Oktober (bulan=10), target rata-rata Nov..Apr (m+1..m+6)
        mat = pd.concat([q.shift(-h) for h in range(1, 7)], axis=1)
        y = mat.mean(axis=1, skipna=False)
        y = y.where(df_m["bulan"] == 10, np.nan)
        return y, ym.shift(-6), 6
    if nama_tugas == "T_musim_kemarau":
        # Diterbitkan akhir April (bulan=4), target rata-rata Mei..Okt (m+1..m+6)
        mat = pd.concat([q.shift(-h) for h in range(1, 7)], axis=1)
        y = mat.mean(axis=1, skipna=False)
        y = y.where(df_m["bulan"] == 4, np.nan)
        return y, ym.shift(-6), 6
    raise ValueError(f"Tugas tidak dikenal: {nama_tugas}")


def buat_mask_fold(
    df_m: pd.DataFrame,
    target_end_ym: pd.Series,
    y_target: pd.Series,
    test_year: int,
    mode: str = "rolling",
    gap_bln: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Membuat mask train & test yang STRICTLY anti-kebocoran:
      - Baris uji: baris dengan tahun terbit == test_year (atau untuk musim: target jatuh di test_year) dan y_target valid.
      - Rolling-origin: train hanya baris yang `target_end_ym <= awal_test - gap_bln bulan`.
      - LOYO: train hanya baris yang TIDAK bersinggungan dengan [awal_test - gap, akhir_test + gap].
    """
    t_start = pd.Timestamp(f"{test_year}-01-01")
    t_end = pd.Timestamp(f"{test_year}-12-01")
    valid_y = y_target.notna().to_numpy()
    ym = df_m["ym"]

    test_mask = (ym >= t_start) & (ym <= t_end) & valid_y
    if mode == "rolling":
        cutoff_train = t_start - pd.DateOffset(months=gap_bln)
        train_mask = (target_end_ym <= cutoff_train).fillna(False).to_numpy() & valid_y
    else:  # loyo dengan gap 3 bulan di kedua sisi
        left_cut = t_start - pd.DateOffset(months=gap_bln)
        right_cut = t_end + pd.DateOffset(months=gap_bln)
        before_ok = (target_end_ym <= left_cut).fillna(False).to_numpy()
        after_ok = (ym >= right_cut).fillna(False).to_numpy()
        train_mask = (before_ok | after_ok) & valid_y
    return train_mask, test_mask


# ---------------------------------------------------------------------------
# 3. Seleksi Fitur DALAM Fold (maks <= 12 fitur) + Fit/Predict Model
# ---------------------------------------------------------------------------
def pilih_fitur_dalam_fold(X_tr: pd.DataFrame, y_tr_anom: np.ndarray, max_k: int = 10) -> List[str]:
    cols = list(X_tr.columns)
    if len(cols) <= max_k:
        return cols
    corrs = []
    for c in cols:
        v = X_tr[c].to_numpy(dtype=float)
        ok = np.isfinite(v) & np.isfinite(y_tr_anom)
        if ok.sum() < 5 or np.std(v[ok]) < 1e-12:
            corrs.append((c, 0.0))
        else:
            corrs.append((c, abs(float(np.corrcoef(v[ok], y_tr_anom[ok])[0, 1]))))
    corrs.sort(key=lambda x: x[1], reverse=True)
    return [c for c, _ in corrs[:max_k]]


def siapkan_matriks_xy(
    df_m: pd.DataFrame,
    y_target: pd.Series,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    group_fitur: str = "full",
    max_k: int = 10,
) -> Dict:
    feat_all, _ = buat_fitur_kausal_dalam_fold(df_m, train_mask, group_fitur=group_fitur)
    # Klimatologi TARGET per bulan-terbit m (dihitung HANYA dari data latih)
    tr_df = pd.DataFrame({"bulan": df_m.loc[train_mask, "bulan"], "y": y_target.loc[train_mask]})
    klim_mean_map = tr_df.groupby("bulan")["y"].mean()
    klim_med_map = tr_df.groupby("bulan")["y"].median()
    g_mean = float(tr_df["y"].mean())
    g_med = float(tr_df["y"].median())

    pk_tr = df_m.loc[train_mask, "bulan"].map(klim_mean_map).fillna(g_mean).to_numpy(dtype=float)
    pk_te = df_m.loc[test_mask, "bulan"].map(klim_mean_map).fillna(g_mean).to_numpy(dtype=float)
    pk_med_te = df_m.loc[test_mask, "bulan"].map(klim_med_map).fillna(g_med).to_numpy(dtype=float)

    y_tr = y_target.loc[train_mask].to_numpy(dtype=float)
    y_te = y_target.loc[test_mask].to_numpy(dtype=float)
    y_tr_anom = y_tr - pk_tr

    # Seleksi fitur hanya di dalam fold latih (maks <= 12)
    X_tr_raw = feat_all.loc[train_mask]
    X_te_raw = feat_all.loc[test_mask]
    sel_cols = pilih_fitur_dalam_fold(X_tr_raw, y_tr_anom, max_k=min(max_k, 12))

    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    X_tr = scl.fit_transform(imp.fit_transform(X_tr_raw[sel_cols]))
    X_te = scl.transform(imp.transform(X_te_raw[sel_cols]))

    return {
        "X_tr": X_tr,
        "X_te": X_te,
        "y_tr": y_tr,
        "y_te": y_te,
        "y_tr_anom": y_tr_anom,
        "pk_tr": pk_tr,
        "pk_te": pk_te,
        "pk_med_te": pk_med_te,
        "sel_cols": sel_cols,
        "X_tr_df": X_tr_raw,
        "X_te_df": X_te_raw,
        "t_tr": df_m.loc[train_mask, "t_idx"].to_numpy(dtype=float),
        "t_te": df_m.loc[test_mask, "t_idx"].to_numpy(dtype=float),
        "q_anom_tr": feat_all.loc[train_mask, "Q_anom_m0"].fillna(0.0).to_numpy(dtype=float) if "Q_anom_m0" in feat_all.columns else np.zeros(train_mask.sum()),
        "q_anom_te": feat_all.loc[test_mask, "Q_anom_m0"].fillna(0.0).to_numpy(dtype=float) if "Q_anom_m0" in feat_all.columns else np.zeros(test_mask.sum()),
        "q_tr_prev3": df_m.loc[train_mask, "Q_90d_T"].to_numpy(dtype=float),
        "q_te_prev3": df_m.loc[test_mask, "Q_90d_T"].to_numpy(dtype=float),
    }


def nested_inner_split(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Split kronologis 80/20 dengan gap 2 baris di dalam data latih fold untuk tuning HP."""
    cut = max(int(n * 0.78), 8)
    val_start = min(cut + 2, n - 3)
    if val_start >= n - 1:
        val_start = max(n - 4, 1)
        cut = max(val_start - 1, 1)
    return np.arange(0, cut), np.arange(val_start, n)


def fit_predict_model(
    nama_model: str,
    pack: Dict,
    trial_log: List[Dict],
    exp_id: str,
    tugas: str,
    fold_yr: int,
) -> Dict:
    """
    Melatih model (pada skala ANOMALI terhadap klimatologi latih, lalu ditambahkan kembali
    ke klimatologi target latih) agar model fokus memprediksi deviasi dari siklus musiman.
    """
    X_tr, X_te = pack["X_tr"], pack["X_te"]
    y_tr, y_tr_anom = pack["y_tr"], pack["y_tr_anom"]
    pk_tr, pk_te, pk_med_te = pack["pk_tr"], pack["pk_te"], pack["pk_med_te"]
    n_tr = len(y_tr)
    i_tr, i_va = nested_inner_split(n_tr)

    out = {"pred": pk_te.copy(), "q_preds": None, "ens_preds": None, "best_hp": {}, "hist": []}

    # --- 5 BASELINE WAJIB ---
    if nama_model == "SEAS_01_Klimatologi_Mean":
        out["pred"] = pk_te.copy()
        # Distribusi klimatologi empiris dari residual latih untuk CRPS baseline
        res_k = y_tr - pk_tr
        out["ens_preds"] = pk_te[:, None] + res_k[None, :]
        return out

    if nama_model == "SEAS_02_Klimatologi_Median":
        out["pred"] = pk_med_te.copy()
        return out

    if nama_model == "SEAS_03_Persistence_Anomali":
        qa_tr, qa_te = pack["q_anom_tr"], pack["q_anom_te"]
        denom = float(np.dot(qa_tr, qa_tr))
        rho = float(np.clip(np.dot(qa_tr, y_tr_anom) / denom, -0.5, 1.0)) if denom > 1e-8 else 0.0
        out["pred"] = np.maximum(0.0, pk_te + rho * qa_te)
        out["best_hp"] = {"rho": round(rho, 4)}
        return out

    if nama_model == "SEAS_04_Persistence_Musim_Lalu":
        # Mempertahankan anomali rata-rata 90 hari terakhir (Q_90d_T - rata2 latih)
        q90_tr = pack["q_tr_prev3"]
        q90_te = pack["q_te_prev3"]
        ok = np.isfinite(q90_tr)
        mean_q90 = float(np.mean(q90_tr[ok])) if ok.any() else float(np.mean(y_tr))
        anom_s = np.where(np.isfinite(q90_te), q90_te - mean_q90, 0.0)
        out["pred"] = np.maximum(0.0, pk_te + 0.5 * anom_s)
        return out

    if nama_model == "SEAS_05_Klimatologi_Tren":
        t_tr, t_te = pack["t_tr"], pack["t_te"]
        if np.std(t_tr) > 0:
            slope, intercept = np.polyfit(t_tr, y_tr_anom, 1)
        else:
            slope, intercept = 0.0, 0.0
        out["pred"] = np.maximum(0.0, pk_te + intercept + slope * t_te)
        out["best_hp"] = {"slope_per_bln": round(float(slope), 4)}
        return out

    # --- MODEL KANDIDAT (GRID SEARCH RINGAN, NESTED) ---
    if nama_model == "SEAS_06_Ridge":
        best_a, best_mse = 10.0, 1e18
        for a in [1.0, 5.0, 20.0, 50.0, 150.0, 500.0]:
            mdl = Ridge(alpha=a, random_state=SEED)
            mdl.fit(X_tr[i_tr], y_tr_anom[i_tr])
            mse_tr = float(np.mean((mdl.predict(X_tr[i_tr]) - y_tr_anom[i_tr]) ** 2))
            mse_va = float(np.mean((mdl.predict(X_tr[i_va]) - y_tr_anom[i_va]) ** 2))
            trial_log.append({"exp_id": exp_id, "tugas": tugas, "fold": fold_yr, "hp": f"alpha={a}", "inner_val_rmse": np.sqrt(mse_va)})
            out["hist"].append({"step": a, "train_rmse": np.sqrt(mse_tr), "val_rmse": np.sqrt(mse_va)})
            if mse_va < best_mse:
                best_mse, best_a = mse_va, a
        mdl = Ridge(alpha=best_a, random_state=SEED).fit(X_tr, y_tr_anom)
        out["pred"] = np.maximum(0.0, pk_te + mdl.predict(X_te))
        out["best_hp"] = {"alpha": best_a, "n_fitur": X_tr.shape[1]}
        return out

    if nama_model == "SEAS_07_ElasticNet":
        best_hp, best_mse = (1.0, 0.5), 1e18
        for a in [0.5, 2.0, 8.0, 20.0]:
            for l1 in [0.2, 0.5, 0.8]:
                mdl = ElasticNet(alpha=a, l1_ratio=l1, max_iter=3000, random_state=SEED)
                mdl.fit(X_tr[i_tr], y_tr_anom[i_tr])
                mse_va = float(np.mean((mdl.predict(X_tr[i_va]) - y_tr_anom[i_va]) ** 2))
                trial_log.append({"exp_id": exp_id, "tugas": tugas, "fold": fold_yr, "hp": f"a={a},l1={l1}", "inner_val_rmse": np.sqrt(mse_va)})
                if mse_va < best_mse:
                    best_mse, best_hp = mse_va, (a, l1)
        mdl = ElasticNet(alpha=best_hp[0], l1_ratio=best_hp[1], max_iter=3000, random_state=SEED).fit(X_tr, y_tr_anom)
        out["pred"] = np.maximum(0.0, pk_te + mdl.predict(X_te))
        out["best_hp"] = {"alpha": best_hp[0], "l1_ratio": best_hp[1]}
        return out

    if nama_model == "SEAS_08_CatBoost_Dangkal":
        best_hp, best_mse = (2, 100, 6.0), 1e18
        for dep in [2, 3]:
            for it in [80, 150]:
                for l2 in [5.0, 12.0]:
                    mdl = CatBoostRegressor(
                        depth=dep, iterations=it, learning_rate=0.04, l2_leaf_reg=l2,
                        random_seed=SEED, verbose=0, allow_writing_files=False,
                    )
                    mdl.fit(X_tr[i_tr], y_tr_anom[i_tr])
                    mse_va = float(np.mean((mdl.predict(X_tr[i_va]) - y_tr_anom[i_va]) ** 2))
                    trial_log.append({"exp_id": exp_id, "tugas": tugas, "fold": fold_yr, "hp": f"d={dep},it={it},l2={l2}", "inner_val_rmse": np.sqrt(mse_va)})
                    if mse_va < best_mse:
                        best_mse, best_hp = mse_va, (dep, it, l2)
        mdl = CatBoostRegressor(
            depth=best_hp[0], iterations=best_hp[1], learning_rate=0.04, l2_leaf_reg=best_hp[2],
            random_seed=SEED, verbose=0, allow_writing_files=False,
        ).fit(X_tr, y_tr_anom)
        out["pred"] = np.maximum(0.0, pk_te + mdl.predict(X_te))
        out["best_hp"] = {"depth": best_hp[0], "iterations": best_hp[1], "l2": best_hp[2]}
        return out

    if nama_model == "SEAS_09_ExtraTrees_Dangkal":
        best_hp, best_mse = (3, 5), 1e18
        for dep in [2, 3, 4]:
            for leaf in [4, 6]:
                mdl = ExtraTreesRegressor(n_estimators=150, max_depth=dep, min_samples_leaf=leaf, random_state=SEED, n_jobs=1)
                mdl.fit(X_tr[i_tr], y_tr_anom[i_tr])
                mse_va = float(np.mean((mdl.predict(X_tr[i_va]) - y_tr_anom[i_va]) ** 2))
                trial_log.append({"exp_id": exp_id, "tugas": tugas, "fold": fold_yr, "hp": f"d={dep},leaf={leaf}", "inner_val_rmse": np.sqrt(mse_va)})
                if mse_va < best_mse:
                    best_mse, best_hp = mse_va, (dep, leaf)
        mdl = ExtraTreesRegressor(n_estimators=200, max_depth=best_hp[0], min_samples_leaf=best_hp[1], random_state=SEED, n_jobs=1).fit(X_tr, y_tr_anom)
        out["pred"] = np.maximum(0.0, pk_te + mdl.predict(X_te))
        out["best_hp"] = {"max_depth": best_hp[0], "min_samples_leaf": best_hp[1]}
        return out

    if nama_model == "SEAS_10_RandomForest_Dangkal":
        best_hp, best_mse = (3, 5), 1e18
        for dep in [2, 3, 4]:
            for leaf in [4, 6]:
                mdl = RandomForestRegressor(n_estimators=150, max_depth=dep, min_samples_leaf=leaf, random_state=SEED, n_jobs=1)
                mdl.fit(X_tr[i_tr], y_tr_anom[i_tr])
                mse_va = float(np.mean((mdl.predict(X_tr[i_va]) - y_tr_anom[i_va]) ** 2))
                trial_log.append({"exp_id": exp_id, "tugas": tugas, "fold": fold_yr, "hp": f"d={dep},leaf={leaf}", "inner_val_rmse": np.sqrt(mse_va)})
                if mse_va < best_mse:
                    best_mse, best_hp = mse_va, (dep, leaf)
        mdl = RandomForestRegressor(n_estimators=200, max_depth=best_hp[0], min_samples_leaf=best_hp[1], random_state=SEED, n_jobs=1).fit(X_tr, y_tr_anom)
        out["pred"] = np.maximum(0.0, pk_te + mdl.predict(X_te))
        out["best_hp"] = {"max_depth": best_hp[0], "min_samples_leaf": best_hp[1]}
        return out

    if nama_model == "SEAS_11_Analog_kNN":
        # Cari analog berdasarkan Nino3.4, IOD/DMI, dan kondisi awal DAS (Q_anom_m0, Q90d_anom)
        analog_cols = [c for c in ["nino34_rlag0", "dmi_rlag0", "Q_anom_m0", "Q90d_anom", "sin_bln", "cos_bln"]
                       if c in pack["X_tr_df"].columns]
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        Atr = scl.fit_transform(imp.fit_transform(pack["X_tr_df"][analog_cols]))
        Ate = scl.transform(imp.transform(pack["X_te_df"][analog_cols]))

        best_k, best_mse = 7, 1e18
        for k in [5, 7, 10, 15]:
            kk = min(k, len(i_tr))
            dists = np.linalg.norm(Atr[i_va][:, None, :] - Atr[i_tr][None, :, :], axis=2)
            idx_nn = np.argsort(dists, axis=1)[:, :kk]
            d_nn = np.take_along_axis(dists, idx_nn, axis=1)
            w = 1.0 / (d_nn + 0.25)
            w = w / np.sum(w, axis=1, keepdims=True)
            p_va = np.sum(w * y_tr_anom[i_tr][idx_nn], axis=1)
            mse_va = float(np.mean((p_va - y_tr_anom[i_va]) ** 2))
            trial_log.append({"exp_id": exp_id, "tugas": tugas, "fold": fold_yr, "hp": f"k={k}", "inner_val_rmse": np.sqrt(mse_va)})
            if mse_va < best_mse:
                best_mse, best_k = mse_va, k

        kk = min(best_k, len(y_tr_anom))
        dists = np.linalg.norm(Ate[:, None, :] - Atr[None, :, :], axis=2)
        idx_nn = np.argsort(dists, axis=1)[:, :kk]
        d_nn = np.take_along_axis(dists, idx_nn, axis=1)
        w = 1.0 / (d_nn + 0.25)
        w = w / np.sum(w, axis=1, keepdims=True)
        anom_ens = y_tr_anom[idx_nn]  # (n_te, kk)
        p_te = np.maximum(0.0, pk_te + np.sum(w * anom_ens, axis=1))
        out["pred"] = p_te
        out["ens_preds"] = np.maximum(0.0, pk_te[:, None] + anom_ens)
        out["best_hp"] = {"k": kk, "fitur_analog": analog_cols}
        return out

    if nama_model == "SEAS_12_QuantileReg_Prob":
        # Regresi Kuantil dengan regularisasi L1 ringan
        best_a, best_pin = 0.5, 1e18
        for a in [0.1, 0.5, 1.5]:
            q50 = QuantileRegressor(quantile=0.5, alpha=a, solver="highs").fit(X_tr[i_tr], y_tr_anom[i_tr])
            mae_va = float(np.mean(np.abs(q50.predict(X_tr[i_va]) - y_tr_anom[i_va])))
            trial_log.append({"exp_id": exp_id, "tugas": tugas, "fold": fold_yr, "hp": f"alpha={a}", "inner_val_rmse": mae_va})
            if mae_va < best_pin:
                best_pin, best_a = mae_va, a
        q_mat = np.zeros((len(X_te), len(QUANTILES)), dtype=float)
        for j, tau in enumerate(QUANTILES):
            qm = QuantileRegressor(quantile=tau, alpha=best_a, solver="highs").fit(X_tr, y_tr_anom)
            q_mat[:, j] = np.maximum(0.0, pk_te + qm.predict(X_te))
        # Pastikan monoton antar kuantil
        q_mat = np.sort(q_mat, axis=1)
        out["pred"] = q_mat[:, QUANTILES.index(0.50)]
        out["q_preds"] = q_mat
        out["best_hp"] = {"alpha": best_a}
        return out

    if nama_model == "SEAS_13_Ensemble_Analog_Ridge":
        r_out = fit_predict_model("SEAS_06_Ridge", pack, [], exp_id, tugas, fold_yr)
        a_out = fit_predict_model("SEAS_11_Analog_kNN", pack, [], exp_id, tugas, fold_yr)
        out["pred"] = 0.55 * r_out["pred"] + 0.45 * a_out["pred"]
        # Geser ansambel analog ke pusat gabungan untuk CRPS
        shift_c = out["pred"] - a_out["pred"]
        out["ens_preds"] = np.maximum(0.0, a_out["ens_preds"] + shift_c[:, None])
        out["best_hp"] = {"w_ridge": 0.55, "w_analog": 0.45}
        return out

    raise ValueError(f"Model tidak dikenal: {nama_model}")


def fit_predict_tercile(
    nama_model: str,
    pack: Dict,
    trial_log: List[Dict],
    exp_id: str,
    tugas: str,
    fold_yr: int,
) -> Dict:
    """Klasifikasi 3 kelas tercile (0=Bawah, 1=Normal, 2=Atas) dengan batas tercile HANYA dari data latih."""
    X_tr, X_te = pack["X_tr"], pack["X_te"]
    y_tr_anom = pack["y_tr_anom"]
    y_te_anom = pack["y_te"] - pack["pk_te"]
    # Batas tercile anomali HANYA dihitung dari data latih dalam fold!
    t1, t2 = np.quantile(y_tr_anom, [1.0 / 3.0, 2.0 / 3.0])
    c_tr = np.digitize(y_tr_anom, [t1, t2])
    c_te = np.digitize(y_te_anom, [t1, t2])

    i_tr, i_va = nested_inner_split(len(c_tr))
    if nama_model == "SEAS_14_Tercile_Logistik":
        best_c, best_ll = 0.2, 1e18
        for C in [0.05, 0.2, 1.0, 5.0]:
            if len(np.unique(c_tr[i_tr])) < 3:
                continue
            clf = LogisticRegression(C=C, max_iter=1000, random_state=SEED).fit(X_tr[i_tr], c_tr[i_tr])
            pr = np.clip(clf.predict_proba(X_tr[i_va]), 1e-6, 1.0)
            ll = float(-np.mean(np.log(pr[np.arange(len(i_va)), c_tr[i_va]])))
            trial_log.append({"exp_id": exp_id, "tugas": tugas, "fold": fold_yr, "hp": f"C={C}", "inner_val_rmse": ll})
            if ll < best_ll:
                best_ll, best_c = ll, C
        clf = LogisticRegression(C=best_c, max_iter=1000, random_state=SEED).fit(X_tr, c_tr)
        probs = clf.predict_proba(X_te)
        return {"y_cls": c_te, "probs": probs, "best_hp": {"C": best_c}}

    if nama_model == "SEAS_15_Tercile_Ordinal":
        # Regresi ordinal kumulatif: P(Y>=1) dan P(Y>=2)
        y1 = (c_tr >= 1).astype(int)
        y2 = (c_tr >= 2).astype(int)
        best_c, best_rps = 0.2, 1e18
        for C in [0.05, 0.2, 1.0, 5.0]:
            if len(np.unique(y1[i_tr])) < 2 or len(np.unique(y2[i_tr])) < 2:
                continue
            m1 = LogisticRegression(C=C, max_iter=1000, random_state=SEED).fit(X_tr[i_tr], y1[i_tr])
            m2 = LogisticRegression(C=C, max_iter=1000, random_state=SEED).fit(X_tr[i_tr], y2[i_tr])
            p_ge1 = m1.predict_proba(X_tr[i_va])[:, 1]
            p_ge2 = np.minimum(p_ge1, m2.predict_proba(X_tr[i_va])[:, 1])
            pr = np.column_stack([1.0 - p_ge1, p_ge1 - p_ge2, p_ge2])
            pr = np.clip(pr, 1e-6, 1.0)
            pr = pr / pr.sum(axis=1, keepdims=True)
            mt = metrik_tercile(c_tr[i_va], pr)
            loss_v = -mt["RPSS"] if np.isfinite(mt["RPSS"]) else 1.0
            trial_log.append({"exp_id": exp_id, "tugas": tugas, "fold": fold_yr, "hp": f"C={C}", "inner_val_rmse": loss_v})
            if loss_v < best_rps:
                best_rps, best_c = loss_v, C
        m1 = LogisticRegression(C=best_c, max_iter=1000, random_state=SEED).fit(X_tr, y1)
        m2 = LogisticRegression(C=best_c, max_iter=1000, random_state=SEED).fit(X_tr, y2)
        p_ge1 = m1.predict_proba(X_te)[:, 1]
        p_ge2 = np.minimum(p_ge1, m2.predict_proba(X_te)[:, 1])
        probs = np.column_stack([1.0 - p_ge1, p_ge1 - p_ge2, p_ge2])
        probs = np.clip(probs, 1e-6, 1.0)
        probs = probs / probs.sum(axis=1, keepdims=True)
        return {"y_cls": c_te, "probs": probs, "best_hp": {"C": best_c}}

    raise ValueError(f"Model tercile tidak dikenal: {nama_model}")


# ---------------------------------------------------------------------------
# 4. Uji Anti-Kebocoran Otomatis (WAJIB)
# ---------------------------------------------------------------------------
def jalankan_uji_kebocoran(df_m: pd.DataFrame) -> bool:
    log_prog("=== UJI ANTI-KEBOCORAN OTOMATIS (3 tanggal potong, acak seluruh data > T) ===")
    y_t, end_ym, _ = bangun_target_tugas(df_m, "T3_musiman")
    rng = np.random.default_rng(12345)
    cut_dates = ["2018-06-01", "2019-12-01", "2021-03-01"]
    model_uji = ["SEAS_06_Ridge", "SEAS_08_CatBoost_Dangkal", "SEAS_11_Analog_kNN", "SEAS_12_QuantileReg_Prob"]

    max_diff_all = 0.0
    for cd in cut_dates:
        T = pd.Timestamp(cd)
        idx_t = df_m.index[df_m["ym"] == T][0]
        yr_t = int(T.year)
        # Mask latih strictly <= T - 3 bulan (termasuk target selesai <= T - 3 bln)
        tr_mask = (end_ym <= (T - pd.DateOffset(months=3))).fillna(False).to_numpy() & y_t.notna().to_numpy()
        te_mask = np.zeros(len(df_m), dtype=bool)
        te_mask[idx_t] = True

        # Buat salinan df_m di mana SEMUA data setelah T diacak total
        df_rand = df_m.copy()
        aft = df_rand["ym"] > T
        for col in ["Q_mean", "Q_median", "Q_max", "Q_min", "P_total", "Q_90d_T", "API_30_T", "API_60_T", "API_90_T",
                    "nino34_rlag0", "nino34_rlag1", "dmi_rlag0", "soi_rlag0", "mjo_amp_rlag0"]:
            if col in df_rand.columns:
                df_rand.loc[aft, col] = rng.uniform(0.0, 999.0, size=int(aft.sum()))
        y_t_rand, _, _ = bangun_target_tugas(df_rand, "T3_musiman")

        p1 = siapkan_matriks_xy(df_m, y_t, tr_mask, te_mask, "full", max_k=10)
        p2 = siapkan_matriks_xy(df_rand, y_t_rand, tr_mask, te_mask, "full", max_k=10)

        for nm in model_uji:
            r1 = fit_predict_model(nm, p1, [], "LEAK_TEST", "T3_musiman", yr_t)["pred"][0]
            r2 = fit_predict_model(nm, p2, [], "LEAK_TEST", "T3_musiman", yr_t)["pred"][0]
            diff = abs(float(r1 - r2))
            max_diff_all = max(max_diff_all, diff)
            if diff > 1e-10:
                log_prog(f"[GAGAL UJI KEBOCORAN] T={cd} model={nm} diff={diff:.8e}")
                return False
    log_prog(f"[LULUS UJI KEBOCORAN] 3 tanggal potong x 4 keluarga model -> max |Δprediksi| = {max_diff_all:.6e}")
    return True


# ---------------------------------------------------------------------------
# 5. Eksekusi Penuh Eksperimen SEAS_01..15 + Ablasi + Horizon 1..12 + LOYO + Sensitivitas
# ---------------------------------------------------------------------------
def evaluasi_satu_kombinasi(
    df_m: pd.DataFrame,
    nama_model: str,
    tugas: str,
    mode_cv: str,
    group_fitur: str,
    trial_log: List[Dict],
    simpan_pred: bool = False,
) -> Dict:
    y_t, end_ym, h_bln = bangun_target_tugas(df_m, tugas)
    years_list = TEST_YEARS_RO if mode_cv == "rolling" else ALL_YEARS_LOYO
    is_tercile = nama_model in ("SEAS_14_Tercile_Logistik", "SEAS_15_Tercile_Ordinal")

    all_y, all_p, all_pk, all_yr, all_ym = [], [], [], [], []
    all_q, all_ens = [], []
    all_c, all_pr = [], []
    conformal_res = []
    cov80_list, cov90_list = [], []
    hp_folds = {}

    for yr in years_list:
        tr_m, te_m = buat_mask_fold(df_m, end_ym, y_t, yr, mode=mode_cv, gap_bln=3)
        if tr_m.sum() < 12 or te_m.sum() == 0:
            continue
        pack = siapkan_matriks_xy(df_m, y_t, tr_m, te_m, group_fitur=group_fitur, max_k=10)
        if is_tercile:
            res = fit_predict_tercile(nama_model, pack, trial_log, nama_model, tugas, yr)
            all_c.append(res["y_cls"])
            all_pr.append(res["probs"])
            all_yr.append(np.full(len(res["y_cls"]), yr))
            all_ym.append(df_m.loc[te_m, "ym"].to_numpy())
            hp_folds[str(yr)] = res["best_hp"]
        else:
            res = fit_predict_model(nama_model, pack, trial_log, nama_model, tugas, yr)
            y_te, p_te, pk_te = pack["y_te"], res["pred"], pack["pk_te"]
            # Conformal kausal (dari residual fold sebelumnya)
            if len(conformal_res) >= 10:
                q80 = float(np.quantile(conformal_res, 0.80))
                q90 = float(np.quantile(conformal_res, 0.90))
                cov80_list.extend((np.abs(y_te - p_te) <= q80).tolist())
                cov90_list.extend((np.abs(y_te - p_te) <= q90).tolist())
            conformal_res.extend(np.abs(y_te - p_te).tolist())

            all_y.append(y_te)
            all_p.append(p_te)
            all_pk.append(pk_te)
            all_yr.append(np.full(len(y_te), yr))
            all_ym.append(df_m.loc[te_m, "ym"].to_numpy())
            if res["q_preds"] is not None:
                all_q.append(res["q_preds"])
            if res["ens_preds"] is not None:
                all_ens.append(res["ens_preds"])
            if res["hist"]:
                pd.DataFrame(res["hist"]).to_csv(DIR_HIST / f"{nama_model}_{tugas}_{mode_cv}_{yr}.csv", index=False)
            hp_folds[str(yr)] = res["best_hp"]

    if is_tercile:
        if not all_c:
            return {"n": 0, "status": "TIDAK_CUKUP_SAMPEL"}
        y_cls = np.concatenate(all_c)
        probs = np.concatenate(all_pr, axis=0)
        mt = metrik_tercile(y_cls, probs)
        mt["hp"] = hp_folds
        mt["years"] = np.concatenate(all_yr)
        mt["ym"] = np.concatenate(all_ym)
        mt["y_cls"] = y_cls
        mt["probs"] = probs
        return mt

    if not all_y:
        return {"n": 0, "status": "TIDAK_CUKUP_SAMPEL"}

    y_cat = np.concatenate(all_y)
    p_cat = np.concatenate(all_p)
    pk_cat = np.concatenate(all_pk)
    yr_cat = np.concatenate(all_yr)
    ym_cat = np.concatenate(all_ym)

    mt = metrik_regresi(y_cat, p_cat, pk_cat)
    ci_lo, ci_hi, pval = block_bootstrap_ci_ss(y_cat, p_cat, pk_cat, yr_cat, n_boot=1000, seed=SEED)
    mt["SS_ci95_lo"] = ci_lo
    mt["SS_ci95_hi"] = ci_hi
    mt["pval_vs_klim"] = pval
    mt["cov80_conformal"] = float(np.mean(cov80_list)) if cov80_list else np.nan
    mt["cov90_conformal"] = float(np.mean(cov90_list)) if cov90_list else np.nan

    # CRPS & CRPSS bila probabilistik tersedia
    if all_q:
        q_cat = np.concatenate(all_q, axis=0)
        crps_m = crps_dari_kuantil(y_cat, q_cat, QUANTILES)
        mt["CRPS"] = float(np.mean(crps_m))
        # Cakupan kuantil 80% (q10..q90) dan 90% (q05..q95)
        mt["cov80_q"] = float(np.mean((y_cat >= q_cat[:, 1]) & (y_cat <= q_cat[:, 5])))
        mt["cov90_q"] = float(np.mean((y_cat >= q_cat[:, 0]) & (y_cat <= q_cat[:, 6])))
    elif all_ens:
        # Hitung CRPS per sampel (bisa beda M antar fold -> hitung per blok lalu gabung)
        crps_parts = [crps_dari_sampel(yi, ei) for yi, ei in zip(all_y, all_ens)]
        mt["CRPS"] = float(np.mean(np.concatenate(crps_parts)))
    else:
        mt["CRPS"] = np.nan

    mt["hp"] = hp_folds
    mt["df_pred"] = pd.DataFrame({
        "ym": ym_cat,
        "tahun_uji": yr_cat,
        "y_obs": y_cat,
        "y_pred": p_cat,
        "y_klim": pk_cat,
    })
    if simpan_pred:
        mt["df_pred"].to_csv(DIR_PRED / f"{nama_model}_{tugas}_{mode_cv}.csv", index=False)
    return mt


def main() -> None:
    t0 = time.time()
    PROG_LOG.write_text("", encoding="utf-8")
    log_prog("=== MEMULAI SERI EKSPERIMEN PREDIKSI MUSIMAN (SEAS_01..SEAS_15) ===")

    df_m = bangun_dataset_bulanan(simpan=True)

    # 1. UJI KEBOCORAN WAJIB
    if not jalankan_uji_kebocoran(df_m):
        log_prog("BERHENTI: Uji anti-kebocoran GAGAL!")
        sys.exit(1)

    trial_log: List[Dict] = []
    registry_rows: List[Dict] = []

    model_regresi = [
        "SEAS_01_Klimatologi_Mean",
        "SEAS_02_Klimatologi_Median",
        "SEAS_03_Persistence_Anomali",
        "SEAS_04_Persistence_Musim_Lalu",
        "SEAS_05_Klimatologi_Tren",
        "SEAS_06_Ridge",
        "SEAS_07_ElasticNet",
        "SEAS_08_CatBoost_Dangkal",
        "SEAS_09_ExtraTrees_Dangkal",
        "SEAS_10_RandomForest_Dangkal",
        "SEAS_11_Analog_kNN",
        "SEAS_12_QuantileReg_Prob",
        "SEAS_13_Ensemble_Analog_Ridge",
    ]
    model_tercile = ["SEAS_14_Tercile_Logistik", "SEAS_15_Tercile_Ordinal"]
    tugas_utama = ["T3_m1", "T3_m2", "T3_m3", "T3_musiman", "T12_tahunan", "T_musim_hujan", "T_musim_kemarau"]

    # Hitung total langkah untuk estimasi sisa waktu
    total_steps = len(model_regresi) * 4 + len(model_tercile) * 2 + 24
    done_steps = 0

    # --- A. TUGAS UTAMA HORIZON 3 BULAN (Rolling-Origin 5 Fold) ---
    hasil_utama_rows = []
    crps_klim_map: Dict[str, float] = {}

    for tugas in ["T3_m1", "T3_m2", "T3_m3", "T3_musiman"]:
        pvals_t = []
        idx_rows_t = []
        for nm in model_regresi:
            done_steps += 1
            elapsed = time.time() - t0
            eta = (elapsed / done_steps) * max(total_steps - done_steps, 0)
            res = evaluasi_satu_kombinasi(
                df_m, nm, tugas, mode_cv="rolling", group_fitur="full",
                trial_log=trial_log, simpan_pred=(nm in ("SEAS_01_Klimatologi_Mean", "SEAS_03_Persistence_Anomali", "SEAS_06_Ridge", "SEAS_11_Analog_kNN", "SEAS_13_Ensemble_Analog_Ridge")),
            )
            if nm == "SEAS_01_Klimatologi_Mean":
                crps_klim_map[tugas] = res.get("CRPS", np.nan)
            crps_k = crps_klim_map.get(tugas, np.nan)
            crpss = float(1.0 - res["CRPS"] / crps_k) if np.isfinite(res.get("CRPS", np.nan)) and np.isfinite(crps_k) and crps_k > 0 else np.nan
            indikatif = "INDIKATIF (n<30)" if res["n"] < 30 else ("TERBATAS (n<40)" if res["n"] < 40 else "UTAMA")
            row = {
                "exp_id": nm,
                "tugas": tugas,
                "cv": "Rolling-Origin 5-Fold (2018-2022)",
                "fitur": "full_DAS+ENSO+IOD+MJO",
                "n": res["n"],
                "status_n": indikatif,
                "MAE": res["MAE"],
                "RMSE": res["RMSE"],
                "KGE": res["KGE"],
                "SS_klim": res["SS_klim"],
                "SS_ci95_lo": res["SS_ci95_lo"],
                "SS_ci95_hi": res["SS_ci95_hi"],
                "pval_vs_klim": res["pval_vs_klim"],
                "NSE_bulanan": res["NSE_bulanan"],
                "CRPS": res.get("CRPS", np.nan),
                "CRPSS": crpss,
                "cov80_conformal": res.get("cov80_conformal", np.nan),
                "cov90_conformal": res.get("cov90_conformal", np.nan),
                "hash_cfg": hash_cfg({"nm": nm, "tugas": tugas, "cv": "rolling"}),
                "label_seleksi": f"terseleksi dari {len(model_regresi)} kandidat",
            }
            idx_rows_t.append(len(hasil_utama_rows))
            pvals_t.append(res["pval_vs_klim"])
            hasil_utama_rows.append(row)
            registry_rows.append({**row, "status": "SELESAI"})
            log_prog(
                f"[{done_steps}/{total_steps}] {nm} | {tugas} | n={res['n']} | SS={res['SS_klim']:+.3f} "
                f"[{res['SS_ci95_lo']:+.3f}, {res['SS_ci95_hi']:+.3f}] | RMSE={res['RMSE']:.2f} | ETA={eta:.0f}s",
                {"step": done_steps, "total": total_steps, "current": f"{nm}:{tugas}", "eta_s": round(eta, 1)},
            )
        # Koreksi Holm antar-model pada tugas ini
        p_holm = koreksi_holm(pvals_t)
        for ri, ph in zip(idx_rows_t, p_holm):
            hasil_utama_rows[ri]["pval_holm"] = ph

    # --- B. TUGAS HORIZON 1 TAHUN & MUSIM HUJAN/KEMARAU (Rolling & LOYO) ---
    hasil_tahunan_rows = []
    for tugas in ["T12_tahunan", "T_musim_hujan", "T_musim_kemarau"]:
        for mode_cv in ["rolling", "loyo"]:
            for nm in ["SEAS_01_Klimatologi_Mean", "SEAS_03_Persistence_Anomali", "SEAS_06_Ridge", "SEAS_11_Analog_kNN", "SEAS_13_Ensemble_Analog_Ridge"]:
                res = evaluasi_satu_kombinasi(df_m, nm, tugas, mode_cv=mode_cv, group_fitur="full", trial_log=trial_log)
                n_ef = res.get("n", 0)
                if n_ef == 0:
                    continue
                status_n = "INDIKATIF (n<30, tidak untuk kesimpulan)" if n_ef < 30 else ("TERBATAS (n<40)" if n_ef < 40 else "CUKUP")
                row = {
                    "exp_id": nm,
                    "tugas": tugas,
                    "cv": "Rolling-Origin (2018-2022)" if mode_cv == "rolling" else "LOYO (gap 3 bln 2 sisi)",
                    "n": n_ef,
                    "status_n": status_n,
                    "MAE": res["MAE"],
                    "RMSE": res["RMSE"],
                    "KGE": res["KGE"],
                    "SS_klim": res["SS_klim"],
                    "SS_ci95_lo": res["SS_ci95_lo"],
                    "SS_ci95_hi": res["SS_ci95_hi"],
                    "NSE_bulanan": res["NSE_bulanan"],
                    "label_seleksi": "terseleksi dari 5 kandidat",
                }
                hasil_tahunan_rows.append(row)
                registry_rows.append({**row, "status": "SELESAI", "hash_cfg": hash_cfg({"nm": nm, "tugas": tugas, "cv": mode_cv})})

    # --- C. TUGAS KATEGORI TERCILE (T3_musiman & T12_tahunan) ---
    hasil_tercile_rows = []
    cm_tercile_dump = {}
    for tugas in ["T3_musiman", "T12_tahunan"]:
        for mode_cv in ["rolling", "loyo"]:
            for nm in model_tercile:
                done_steps += 1
                res = evaluasi_satu_kombinasi(df_m, nm, tugas, mode_cv=mode_cv, group_fitur="full", trial_log=trial_log)
                if res.get("n", 0) == 0:
                    continue
                status_n = "INDIKATIF (n<30)" if res["n"] < 30 else "UTAMA"
                row = {
                    "exp_id": nm,
                    "tugas": tugas,
                    "cv": mode_cv,
                    "n": res["n"],
                    "status_n": status_n,
                    "Akurasi_vs_Acak33": res["Acc"],
                    "Selisih_vs_Acak": res["Acc"] - (1.0 / 3.0),
                    "HSS": res["HSS"],
                    "RPSS": res["RPSS"],
                    "label_seleksi": "terseleksi dari 2 kandidat tercile",
                }
                hasil_tercile_rows.append(row)
                registry_rows.append({**row, "status": "SELESAI", "hash_cfg": hash_cfg({"nm": nm, "tugas": tugas, "cv": mode_cv})})
                cm_tercile_dump[f"{nm}_{tugas}_{mode_cv}"] = res["cm"]
                log_prog(f"[TERCILE] {nm} | {tugas} ({mode_cv}) | n={res['n']} | Acc={res['Acc']:.3f} | HSS={res['HSS']:+.3f} | RPSS={res['RPSS']:+.3f}")

    # --- D. KURVA SKILL VS HORIZON (h = 1..12 bulan, Rolling-Origin) ---
    kurva_h_rows = []
    for h in range(1, 13):
        tg = f"H_{h}"
        for nm in ["SEAS_01_Klimatologi_Mean", "SEAS_03_Persistence_Anomali", "SEAS_06_Ridge", "SEAS_11_Analog_kNN", "SEAS_13_Ensemble_Analog_Ridge"]:
            res = evaluasi_satu_kombinasi(df_m, nm, tg, mode_cv="rolling", group_fitur="full", trial_log=[])
            kurva_h_rows.append({
                "horizon_bln": h,
                "exp_id": nm,
                "n": res["n"],
                "MAE": res["MAE"],
                "RMSE": res["RMSE"],
                "SS_klim": res["SS_klim"],
                "SS_ci95_lo": res["SS_ci95_lo"],
                "SS_ci95_hi": res["SS_ci95_hi"],
                "NSE_bulanan": res["NSE_bulanan"],
                "pval_vs_klim": res["pval_vs_klim"],
            })

    # --- E. ABLASI WAJIB: Klimatologi vs +DAS vs +ENSO/IOD/MJO ---
    ablasi_rows = []
    for tugas in ["T3_m1", "T3_m2", "T3_m3", "T3_musiman"]:
        for grp, lbl in [("das_only", "+Kondisi Awal DAS saja"), ("iklim_only", "+ENSO/IOD/MJO saja"), ("full", "+DAS + ENSO/IOD/MJO")]:
            for nm in ["SEAS_06_Ridge", "SEAS_11_Analog_kNN"]:
                res = evaluasi_satu_kombinasi(df_m, nm, tugas, mode_cv="rolling", group_fitur=grp, trial_log=[])
                ablasi_rows.append({
                    "tugas": tugas,
                    "model": nm,
                    "grup_fitur": lbl,
                    "n": res["n"],
                    "RMSE": res["RMSE"],
                    "SS_klim": res["SS_klim"],
                    "SS_ci95_lo": res["SS_ci95_lo"],
                    "SS_ci95_hi": res["SS_ci95_hi"],
                    "pval_vs_klim": res["pval_vs_klim"],
                })

    # --- F. ANALISIS PER MUSIM (Target di Musim Hujan Nov-Apr vs Kemarau Mei-Okt) ---
    musim_rows = []
    for tugas in ["T3_m1", "T3_m2", "T3_m3", "T3_musiman"]:
        for nm in ["SEAS_01_Klimatologi_Mean", "SEAS_03_Persistence_Anomali", "SEAS_06_Ridge", "SEAS_11_Analog_kNN", "SEAS_13_Ensemble_Analog_Ridge"]:
            fp = DIR_PRED / f"{nm}_{tugas}_rolling.csv"
            if not fp.exists():
                continue
            dp = pd.read_csv(fp)
            dp["ym"] = pd.to_datetime(dp["ym"])
            # Bulan target pertama (m+1) menentukan musim target
            bln_t = ((dp["ym"].dt.month) % 12) + 1
            is_hujan = bln_t.isin([11, 12, 1, 2, 3, 4])
            for m_lbl, msk in [("Musim Hujan (Nov-Apr)", is_hujan), ("Musim Kemarau (Mei-Okt)", ~is_hujan)]:
                sub = dp[msk]
                mt = metrik_regresi(sub["y_obs"].to_numpy(), sub["y_pred"].to_numpy(), sub["y_klim"].to_numpy())
                musim_rows.append({"tugas": tugas, "musim": m_lbl, "exp_id": nm, **mt})

    # --- G. LOYO & TABEL PER TAHUN (Termasuk Tahun Ekstrem El Nino 2015 & La Nina 2020-2021) ---
    loyo_rows = []
    tahun_ekstrem_rows = []
    for nm in ["SEAS_01_Klimatologi_Mean", "SEAS_03_Persistence_Anomali", "SEAS_06_Ridge", "SEAS_11_Analog_kNN", "SEAS_13_Ensemble_Analog_Ridge"]:
        res_loyo = evaluasi_satu_kombinasi(df_m, nm, "T3_musiman", mode_cv="loyo", group_fitur="full", trial_log=[], simpan_pred=True)
        loyo_rows.append({
            "exp_id": nm,
            "tugas": "T3_musiman",
            "cv": "LOYO (2013, 2015-2022, gap 3 bln 2 sisi)",
            "n": res_loyo["n"],
            "MAE": res_loyo["MAE"],
            "RMSE": res_loyo["RMSE"],
            "KGE": res_loyo["KGE"],
            "SS_klim": res_loyo["SS_klim"],
            "SS_ci95_lo": res_loyo["SS_ci95_lo"],
            "SS_ci95_hi": res_loyo["SS_ci95_hi"],
            "NSE_bulanan": res_loyo["NSE_bulanan"],
        })
        dp = res_loyo["df_pred"]
        for yr_g, g in dp.groupby("tahun_uji"):
            mt_y = metrik_regresi(g["y_obs"].to_numpy(), g["y_pred"].to_numpy(), g["y_klim"].to_numpy())
            ket = "El Nino kuat (2015)" if yr_g == 2015 else ("La Nina (2020-2021)" if yr_g in (2020, 2021) else ("Pergeseran kurva (2017/2018)" if yr_g in (2017, 2018) else "Normal"))
            tahun_ekstrem_rows.append({
                "tahun": int(yr_g),
                "kategori_tahun": ket,
                "exp_id": nm,
                "n_bln": mt_y["n"],
                "Q_obs_mean": float(g["y_obs"].mean()),
                "Q_pred_mean": float(g["y_pred"].mean()),
                "Q_klim_mean": float(g["y_klim"].mean()),
                "MAE": mt_y["MAE"],
                "RMSE": mt_y["RMSE"],
                "SS_klim": mt_y["SS_klim"],
            })

    # --- H. SENSITIVITAS CELAH 2014 & PERGESERAN KURVA DEBIT (2017/2018/2021) ---
    sens_rows = []
    df_no2013 = df_m[df_m["tahun"] >= 2015].reset_index(drop=True)
    for lbl_s, d_use in [("Penuh (2013 + 2015-2022, celah 2014)", df_m), ("Tanpa 2013 (2015-2022 saja, tanpa celah)", df_no2013)]:
        for nm in ["SEAS_01_Klimatologi_Mean", "SEAS_06_Ridge", "SEAS_11_Analog_kNN", "SEAS_13_Ensemble_Analog_Ridge"]:
            r_s = evaluasi_satu_kombinasi(d_use, nm, "T3_musiman", mode_cv="rolling", group_fitur="full", trial_log=[])
            sens_rows.append({
                "uji_sensitivitas": lbl_s,
                "exp_id": nm,
                "n": r_s["n"],
                "RMSE": r_s["RMSE"],
                "SS_klim": r_s["SS_klim"],
                "SS_ci95_lo": r_s["SS_ci95_lo"],
                "SS_ci95_hi": r_s["SS_ci95_hi"],
            })

    # Simpan semua CSV & XLSX
    df_utama = pd.DataFrame(hasil_utama_rows)
    df_tahun = pd.DataFrame(hasil_tahunan_rows)
    df_terc = pd.DataFrame(hasil_tercile_rows)
    df_kurva = pd.DataFrame(kurva_h_rows)
    df_abl = pd.DataFrame(ablasi_rows)
    df_mus = pd.DataFrame(musim_rows)
    df_loyo = pd.DataFrame(loyo_rows)
    df_eks = pd.DataFrame(tahun_ekstrem_rows)
    df_sens = pd.DataFrame(sens_rows)
    df_reg = pd.DataFrame(registry_rows)
    df_tri = pd.DataFrame(trial_log)

    df_reg.to_csv(REG_CSV, index=False)
    df_tri.to_csv(TRIALS_CSV, index=False)
    df_utama.to_csv(DIR_TAB / "T01_hasil_utama_3bulan_rolling.csv", index=False)
    df_tahun.to_csv(DIR_TAB / "T02_hasil_1tahun_dan_musim.csv", index=False)
    df_terc.to_csv(DIR_TAB / "T03_hasil_tercile.csv", index=False)
    df_kurva.to_csv(DIR_TAB / "T04_kurva_skill_horizon_1_12.csv", index=False)
    df_abl.to_csv(DIR_TAB / "T05_ablasi_das_vs_enso_iod.csv", index=False)
    df_mus.to_csv(DIR_TAB / "T06_hasil_per_musim_hujan_kemarau.csv", index=False)
    df_loyo.to_csv(DIR_TAB / "T07_hasil_loyo_T3_musiman.csv", index=False)
    df_eks.to_csv(DIR_TAB / "T08_evaluasi_per_tahun_ekstrem.csv", index=False)
    df_sens.to_csv(DIR_TAB / "T09_sensitivitas_celah2014.csv", index=False)
    (DIR_TAB / "T03b_matriks_konfusi_tercile.json").write_text(json.dumps(cm_tercile_dump, indent=2), encoding="utf-8")

    # Gabung semua ke satu file Excel rapi
    xlsx_path = DIR_TAB / "semua_tabel_seasonal.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
        df_utama.to_excel(xw, sheet_name="T01_Utama_3Bln", index=False)
        df_tahun.to_excel(xw, sheet_name="T02_1Thn_Musim", index=False)
        df_terc.to_excel(xw, sheet_name="T03_Tercile", index=False)
        df_kurva.to_excel(xw, sheet_name="T04_Horizon_1_12", index=False)
        df_abl.to_excel(xw, sheet_name="T05_Ablasi_ENSO", index=False)
        df_mus.to_excel(xw, sheet_name="T06_Per_Musim", index=False)
        df_loyo.to_excel(xw, sheet_name="T07_LOYO", index=False)
        df_eks.to_excel(xw, sheet_name="T08_Tahun_Ekstrem", index=False)
        df_sens.to_excel(xw, sheet_name="T09_Sensitivitas", index=False)

    tot_s = time.time() - t0
    log_prog(
        f"=== SEMUA EKSPERIMEN SEASONAL SELESAI dalam {tot_s:.1f}s | {len(df_reg)} baris registry | {len(df_tri)} trial ===",
        {"status": "SELESAI", "durasi_detik": round(tot_s, 1), "n_registry": len(df_reg), "n_trials": len(df_tri)},
    )


if __name__ == "__main__":
    main()
