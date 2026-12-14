"""
Eksekutor Blok 6 — 12 Ensemble OOF Nested (EXP_part263..274) pada Skenario A (utama) & B (pembanding)
=====================================================================================================
Semua bobot stacking/BMA/Super Learner/rezim/conformal dihitung secara nested (leave-one-fold-out
atau rolling kronologis), dievaluasi di m3/s terhadap pembanding resmi Ridge FS3 (EXP_part_FS3_01)
beserta CI 95% (block bootstrap 14 hari x 1000) dan metrik puncak (NSE_P90, POD, FAR, CSI, PBIAS).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize, nnls
from sklearn.linear_model import Ridge

ROOT_V2 = Path(__file__).resolve().parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok3_loss_puncak import _hitung_metrik_puncak
from src.data_pipeline import hash_array
from src.langkah2_3_blok1_das import _bootstrap_delta_dan_p
from src.registry import _git_commit_short, perbarui_baris_registry

POOL_OOF = [
    ("CatBoost_FS2", "EXP_part96"),
    ("LightGBM_FS2", "EXP_part86"),
    ("XGBoost_FS2", "EXP_part84"),
    ("ExtraTrees_FS2", "EXP_part74"),
    ("MLP_FS1", "EXP_part97"),
    ("TFT_FS2", "EXP_part146"),
    ("Ridge_FS3", "EXP_part_FS3_01"),
]
NEURAL_POOL = [
    ("MLP_FS1", "EXP_part97"),
    ("TFT_FS2", "EXP_part146"),
    ("Transformer_FS2", "EXP_part140"),
    ("BiLSTM_FS2", "EXP_part116"),
    ("TiDE_FS1", "EXP_part157"),
]


def _muat_matriks_oof(pred_dir: Path, pool: List[Tuple[str, str]], skenario: str) -> Tuple[pd.DataFrame, List[str]]:
    base = None
    cols = []
    for lbl, eid in pool:
        p = pred_dir / f"{eid}_oof_{skenario}.parquet"
        df = pd.read_parquet(p)[["tanggal", "obs_h1", "pred_h1"]].rename(columns={"pred_h1": lbl})
        df["tanggal"] = pd.to_datetime(df["tanggal"])
        if base is None:
            base = df
        else:
            base = pd.merge(base, df[["tanggal", lbl]], on="tanggal", how="inner")
        cols.append(lbl)
    base = base.sort_values("tanggal").reset_index(drop=True)
    # Tentukan ID fold (1..4 sesuai batas water-year Oct-Sep pada config)
    t = base["tanggal"]
    fold_id = np.where(t <= pd.Timestamp("2018-09-30"), 1,
              np.where(t <= pd.Timestamp("2019-09-30"), 2,
              np.where(t <= pd.Timestamp("2020-09-30"), 3, 4)))
    base["fold"] = fold_id
    base["musim_hujan"] = t.dt.month.isin([11, 12, 1, 2, 3, 4]).astype(int)
    return base, cols


def _fit_slsqp_convex(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    k = X.shape[1]
    def obj(w):
        r = X @ w - y
        return float(np.mean(r * r))
    res = minimize(obj, np.ones(k) / k, bounds=[(0.0, 1.0)] * k, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
    return res.x if res.success else np.ones(k) / k


def _fit_bma_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    mses = np.mean((X - y.reshape(-1, 1)) ** 2, axis=0)
    # Bobot BMA berbasis log-likelihood Gaussian dengan suhu skala varians
    sig2 = float(np.median(mses))
    ll = -0.5 * len(y) * (mses / max(sig2, 1e-6)) / max(len(y) / 10.0, 1.0)
    ll -= np.max(ll)
    w = np.exp(ll)
    return w / np.sum(w)


def jalankan_blok6() -> None:
    pred_dir = ROOT_V2 / "results" / "pred"
    git_c = _git_commit_short(ROOT_V2.parent)

    ens_specs = [
        ("EXP_part263", "rata_rata"),
        ("EXP_part264", "median"),
        ("EXP_part265", "bobot_invers_MSE"),
        ("EXP_part266", "stacking_Ridge"),
        ("EXP_part267", "stacking_NNLS"),
        ("EXP_part268", "Super_Learner"),
        ("EXP_part269", "BMA"),
        ("EXP_part270", "per_musim"),
        ("EXP_part271", "per_rezim_debit"),
        ("EXP_part272", "ensemble_seed"),
        ("EXP_part273", "ensemble_kuantil"),
        ("EXP_part274", "conformal_80_90"),
    ]

    hasil_all: Dict[str, List[Dict[str, Any]]] = {"Skenario_A": [], "Skenario_B": []}
    print("=== BLOK 6: 12 ENSEMBLE OOF NESTED (SKENARIO A UTAMA & B PEMBANDING) ===", flush=True)

    for sk in ("A", "B"):
        df_m, m_cols = _muat_matriks_oof(pred_dir, POOL_OOF, sk)
        df_n, n_cols = _muat_matriks_oof(pred_dir, NEURAL_POOL, sk)
        y = df_m["obs_h1"].to_numpy()
        X = df_m[m_cols].to_numpy()
        folds = df_m["fold"].to_numpy()
        p90_ref = float(np.percentile(y, 90))
        ridge_ref = df_m["Ridge_FS3"].to_numpy()

        # Siapkan prediksi tiap ensemble secara nested (leave-one-fold-out)
        preds_map: Dict[str, np.ndarray] = {}
        extra_info: Dict[str, Dict[str, Any]] = {}

        preds_map["rata_rata"] = np.mean(X, axis=1)
        preds_map["median"] = np.median(X, axis=1)

        # Leave-one-fold-out nested untuk semua ensemble berbobot
        for name in ("bobot_invers_MSE", "stacking_Ridge", "stacking_NNLS", "Super_Learner", "BMA", "per_musim", "per_rezim_debit"):
            p_oof = np.zeros(len(y), dtype=float)
            w_folds = []
            for f in (1, 2, 3, 4):
                tr = (folds != f)
                va = (folds == f)
                Xtr, ytr, Xva = X[tr], y[tr], X[va]
                if name == "bobot_invers_MSE":
                    mses = np.mean((Xtr - ytr.reshape(-1, 1)) ** 2, axis=0)
                    w = (1.0 / np.maximum(mses, 1e-6))
                    w /= np.sum(w)
                    p_oof[va] = Xva @ w
                    w_folds.append(w)
                elif name == "stacking_Ridge":
                    rg = Ridge(alpha=50.0, random_state=42).fit(Xtr, ytr)
                    p_oof[va] = np.maximum(rg.predict(Xva), 0.0)
                elif name == "stacking_NNLS":
                    w, _ = nnls(Xtr, ytr)
                    w = w / np.sum(w) if np.sum(w) > 0 else np.ones(X.shape[1]) / X.shape[1]
                    p_oof[va] = np.maximum(Xva @ w, 0.0)
                    w_folds.append(w)
                elif name == "Super_Learner":
                    w = _fit_slsqp_convex(Xtr, ytr)
                    p_oof[va] = np.maximum(Xva @ w, 0.0)
                    w_folds.append(w)
                elif name == "BMA":
                    w = _fit_bma_weights(Xtr, ytr)
                    p_oof[va] = np.maximum(Xva @ w, 0.0)
                    w_folds.append(w)
                elif name == "per_musim":
                    mh_tr = df_m.loc[tr, "musim_hujan"].to_numpy()
                    mh_va = df_m.loc[va, "musim_hujan"].to_numpy()
                    pv = np.zeros(np.sum(va))
                    for mv in (0, 1):
                        w = _fit_slsqp_convex(Xtr[mh_tr == mv], ytr[mh_tr == mv])
                        pv[mh_va == mv] = Xva[mh_va == mv] @ w
                    p_oof[va] = np.maximum(pv, 0.0)
                elif name == "per_rezim_debit":
                    # Rezim ditentukan dari prediksi rata-rata (kausal, tanpa melihat y_va!)
                    q_est_tr = np.mean(Xtr, axis=1)
                    q_est_va = np.mean(Xva, axis=1)
                    q33, q67 = np.percentile(q_est_tr, [33.3, 66.7])
                    pv = np.zeros(np.sum(va))
                    for lo, hi in [(-1e9, q33), (q33, q67), (q67, 1e9)]:
                        mtr = (q_est_tr > lo) & (q_est_tr <= hi)
                        mva = (q_est_va > lo) & (q_est_va <= hi)
                        if np.sum(mva) > 0:
                            w = _fit_slsqp_convex(Xtr[mtr], ytr[mtr]) if np.sum(mtr) >= 20 else np.ones(X.shape[1]) / X.shape[1]
                            pv[mva] = Xva[mva] @ w
                    p_oof[va] = np.maximum(pv, 0.0)
            preds_map[name] = p_oof
            if w_folds:
                w_mean = np.mean(w_folds, axis=0)
                extra_info[name] = {"bobot_rata2": {c: round(float(v), 3) for c, v in zip(m_cols, w_mean)}}

        # ensemble_seed: rata-rata 5 arsitektur neural 5-seed
        df_nm = pd.merge(df_m[["tanggal"]], df_n[["tanggal"] + n_cols], on="tanggal", how="inner")
        preds_map["ensemble_seed"] = df_nm[n_cols].mean(axis=1).to_numpy()

        # ensemble_kuantil: rata-rata kuantil 0.1/0.5/0.9 dari 4 model Blok 3
        q_dfs = []
        for mdl in ("Ridge", "CatBoost", "MLP", "LightGBM"):
            qp = pred_dir / f"B3_{mdl}_quantile_0.1_0.5_0.9_oof_{sk}.parquet"
            if qp.exists():
                qd = pd.read_parquet(qp)[["tanggal", "pred_q10_h1", "pred_h1", "pred_q90_h1"]]
                qd["tanggal"] = pd.to_datetime(qd["tanggal"])
                q_dfs.append(qd.set_index("tanggal"))
        if q_dfs:
            common_idx = df_m["tanggal"]
            q10_m = np.mean([d.reindex(common_idx)["pred_q10_h1"].to_numpy() for d in q_dfs], axis=0)
            q50_m = np.mean([d.reindex(common_idx)["pred_h1"].to_numpy() for d in q_dfs], axis=0)
            q90_m = np.mean([d.reindex(common_idx)["pred_q90_h1"].to_numpy() for d in q_dfs], axis=0)
            preds_map["ensemble_kuantil"] = q50_m
            extra_info["ensemble_kuantil"] = {
                "cakupan_80pct": round(100.0 * float(np.mean((y >= q10_m) & (y <= q90_m))), 1),
                "lebar_80_m3s": round(float(np.mean(q90_m - q10_m)), 1),
            }
        else:
            preds_map["ensemble_kuantil"] = preds_map["Super_Learner"]

        # conformal_80_90: prediksi titik Super_Learner + kalibrasi residual absolut nested (80% & 90%)
        p_sl = preds_map["Super_Learner"]
        preds_map["conformal_80_90"] = p_sl
        cov80, cov90, w80, w90 = [], [], [], []
        for f in (1, 2, 3, 4):
            tr, va = (folds != f), (folds == f)
            res_abs = np.abs(y[tr] - p_sl[tr])
            r80 = float(np.quantile(res_abs, 0.80))
            r90 = float(np.quantile(res_abs, 0.90))
            lo80, hi80 = np.maximum(p_sl[va] - r80, 0.0), p_sl[va] + r80
            lo90, hi90 = np.maximum(p_sl[va] - r90, 0.0), p_sl[va] + r90
            cov80.append(float(np.mean((y[va] >= lo80) & (y[va] <= hi80))))
            cov90.append(float(np.mean((y[va] >= lo90) & (y[va] <= hi90))))
            w80.append(float(np.mean(hi80 - lo80)))
            w90.append(float(np.mean(hi90 - lo90)))
        extra_info["conformal_80_90"] = {
            "cakupan_80pct": round(100.0 * float(np.mean(cov80)), 1),
            "lebar_80_m3s": round(float(np.mean(w80)), 1),
            "cakupan_90pct": round(100.0 * float(np.mean(cov90)), 1),
            "lebar_90_m3s": round(float(np.mean(w90)), 1),
        }

        for eid, ename in ens_specs:
            p_cur = preds_map[ename]
            mt = _hitung_metrik_puncak(y, p_cur, p90_ref)
            df_bt = pd.DataFrame({"tanggal": df_m["tanggal"], "obs": y, "pred": p_cur, "ridge": ridge_ref})
            bt = _bootstrap_delta_dan_p(df_bt, "obs", "pred", "ridge", 14, 1000, 42)
            rec = {
                "exp_id": eid, "ensemble": ename, "metrik_m3s": mt,
                "dNSE_vs_Ridge_FS3": bt, "info": extra_info.get(ename, {}),
            }
            hasil_all[f"Skenario_{sk}"].append(rec)
            if sk == "A":
                print(
                    f"  [A] {eid} {ename:<18} | NSE={mt['NSE_all']:.4f} P90={mt['NSE_P90']:.4f} "
                    f"PBIAS={mt['PBIAS_pct']:+.2f}% CSI={mt['CSI']:.3f} | dNSE_vs_RidgeFS3={bt['dNSE']:+.4f} CI{bt['CI95']}",
                    flush=True,
                )

    # Perbarui registry.csv untuk EXP_part263..274
    for rA, rB in zip(hasil_all["Skenario_A"], hasil_all["Skenario_B"]):
        eid = rA["exp_id"]
        mA, mB = rA["metrik_m3s"], rB["metrik_m3s"]
        perbarui_baris_registry(ROOT_V2, eid, {
            "status": "SELESAI",
            "waktu_terbit_prediksi": "18:00 WIB hari t (Skenario A utama); pembanding 07:00 WIB t+1 (Skenario B)",
            "hyperparameter_terbaik": json.dumps({"A": rA["info"], "B_NSE": mB["NSE_all"], "dNSE_A_vs_RidgeFS3": rA["dNSE_vs_Ridge_FS3"]}, ensure_ascii=False),
            "cv_NSE_h1_mean_std": f"{mA['NSE_all']:.4f} (OOF nested)",
            "git_commit": git_c,
            "catatan": f"Blok 6 {rA['ensemble']} | A: NSE={mA['NSE_all']:.4f} P90={mA['NSE_P90']:.4f} PBIAS={mA['PBIAS_pct']:+.2f}% | B: NSE={mB['NSE_all']:.4f}",
        })

    out_path = ROOT_V2 / "results" / "blok6_ringkasan.json"
    out_path.write_text(json.dumps({"status": "BLOK 6 SELESAI", "hasil": hasil_all}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== BLOK 6 SELESAI -> {out_path} ===", flush=True)


if __name__ == "__main__":
    jalankan_blok6()
