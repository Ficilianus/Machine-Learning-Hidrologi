"""
Revisi Blok 3, Blok 6, & Blok 7 sesuai 5 Butir Perbaikan:
1. Metrik ganda eksplisit: Rata-rata 4-Fold (Mean +- SD) DAN OOF Gabungan untuk Persistence, Ridge FS3, & terbaik.
2. Perbaiki skala CatBoost Huber/log_Q (EXP_part182_fix: delta dari sigma residual + l2_leaf_reg + clip) tanpa menghapus EXP_part182.
3. Blok 6 Ensemble dengan PILIHAN ANGGOTA 100% NESTED (memilih Top-7 keluarga model hanya dari 3 fold latih) + bobot nested.
4. Metrik puncak diperluas: RMSE_P90 (m3/s), MARE_P90 (%), Galat_Relatif_P90 (%), POD/FAR/CSI, PBIAS (%), dan NSE_P90 (pelengkap).
5. Ulangi EXP_part276 & EXP_part280 pada Skenario B untuk 3 model (Ridge Interaksi, CatBoost, MLP) + rentang antarmodel + n sel + [EKSTRAP].
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from catboost import CatBoostRegressor
from scipy.optimize import minimize, nnls
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT_V2 = Path(__file__).resolve().parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok2_kompetisi import SEEDS_5, TCOLS, _decode_target, _encode_target, _split_inner_kronologis, bangun_fitur_fs
from src.data_pipeline import ambil_uji_lama, buat_4fold_rolling_origin, hash_array
from src.langkah2_3_blok1_das import _bootstrap_delta_dan_p, muat_data_dengan_hujan_das
from src.metrics import evaluasi_horizon, hitung_nse
from src.models_blok2 import ALL_22_MODELS, DEVICE, _MLPNet, latih_neural_gpu
from src.registry import _git_commit_short, perbarui_baris_registry, tambah_atau_perbarui_baris_registry


def metrik_lengkap_ganda(
    df_oof: pd.DataFrame,
    col_pred: str = "pred_h1",
    col_obs: str = "obs_h1",
) -> Dict[str, Any]:
    """
    Menghitung metrik pada DUA definisi sekaligus secara eksplisit:
    (a) Rata-rata 4-Fold (Mean +- SD)
    (b) OOF Gabungan + metrik puncak lengkap (RMSE_P90, MARE_P90, Galat_Relatif_P90, POD/FAR/CSI, PBIAS, NSE_P90 pelengkap).
    Semua dalam m3/s.
    """
    d = df_oof.copy()
    d["tanggal"] = pd.to_datetime(d["tanggal"])
    t = d["tanggal"]
    d["fold"] = np.where(t <= pd.Timestamp("2018-09-30"), 1,
                np.where(t <= pd.Timestamp("2019-09-30"), 2,
                np.where(t <= pd.Timestamp("2020-09-30"), 3, 4)))

    y = d[col_obs].to_numpy(dtype=float)
    p = d[col_pred].to_numpy(dtype=float)

    fold_nses = [hitung_nse(g[col_obs].to_numpy(), g[col_pred].to_numpy()) for _, g in d.groupby("fold")]
    p90 = float(np.percentile(y, 90))
    m_all = evaluasi_horizon(y, p, y, p90)
    mp90 = y >= p90
    rmse_p90 = float(np.sqrt(np.mean((p[mp90] - y[mp90]) ** 2)))
    rel_err = 100.0 * (p[mp90] - y[mp90]) / np.maximum(y[mp90], 1e-6)
    mare_p90 = float(np.mean(np.abs(rel_err)))
    mre_p90 = float(np.mean(rel_err))
    nse_p90 = float(hitung_nse(y[mp90], p[mp90]))

    return {
        "NSE_rata2_4fold": f"{np.mean(fold_nses):.4f} +- {np.std(fold_nses):.4f}",
        "NSE_rata2_4fold_mean": round(float(np.mean(fold_nses)), 4),
        "NSE_OOF_gabungan": round(float(m_all["NSE"]), 4),
        "RMSE_all": round(float(m_all["RMSE"]), 2),
        "PBIAS_pct": round(float(m_all["PBIAS"]), 2),
        "RMSE_P90_m3s": round(rmse_p90, 2),
        "MARE_P90_pct": round(mare_p90, 2),
        "Galat_Relatif_P90_pct": round(mre_p90, 2),
        "POD": round(float(m_all["POD_p90"]), 4),
        "FAR": round(float(m_all["FAR_p90"]), 4),
        "CSI": round(float(m_all["CSI_p90"]), 4),
        "NSE_P90_pelengkap": round(nse_p90, 4),
        "ditolak_pbias": bool(abs(float(m_all["PBIAS"])) > 10.0),
    }


def butir2_perbaiki_catboost_huber(cfg: Dict[str, Any], git_c: str) -> Dict[str, Any]:
    """Jalankan ulang CatBoost Huber log_Q sebagai EXP_part182_fix dengan delta dari sigma residual + l2_leaf_reg + clip."""
    print("=== BUTIR 2: PERBAIKAN CATBOOST HUBER log_Q (EXP_part182_fix) ===", flush=True)
    res_out = {}
    for sk in ("A", "B"):
        df_h = muat_data_dengan_hujan_das(cfg, sk, include_pda_2014=False)
        df_f, feats = bangun_fitur_fs(df_h, "FS2", jendela=7)
        folds = buat_4fold_rolling_origin(df_f, cfg)
        oof_rows = []
        deltas_used = []

        for fid, ftr, fva in folds:
            X_tr = ftr[feats].to_numpy(dtype=np.float32)
            q_tr = ftr["debit_t"].to_numpy()
            y_tr = ftr[TCOLS].to_numpy()
            X_va = fva[feats].to_numpy(dtype=np.float32)
            q_va = fva["debit_t"].to_numpy()
            y_va = fva[TCOLS].to_numpy()

            y_tr_l = _encode_target(y_tr, q_tr, "log_Q")
            lo_clip = float(np.min(y_tr_l[:, 0]) - 0.35)
            hi_clip = float(np.max(y_tr_l[:, 0]) + 0.35)

            # Estimasi sigma RESIDUAL log_Q di dalam fold (bukan total std log_Q!) via Ridge cepat
            idx1, idx2 = _split_inner_kronologis(len(ftr), gap=3, frac_train=0.82)
            sc_r = StandardScaler()
            rg_res = Ridge(alpha=50.0).fit(sc_r.fit_transform(X_tr[idx1]), y_tr_l[idx1, 0])
            res_in = y_tr_l[idx2, 0] - rg_res.predict(sc_r.transform(X_tr[idx2]))
            sigma_res = float(np.std(res_in))
            delta_h = max(1.35 * sigma_res, 0.08)
            deltas_used.append(round(delta_h, 4))

            # Nested inner HP selection
            cands = [
                {"iterations": 300, "depth": 4, "learning_rate": 0.04, "l2_leaf_reg": 6.0},
                {"iterations": 350, "depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 10.0},
            ]
            best_hp, best_sc = cands[0], -1e9
            for hp in cands:
                m_i = CatBoostRegressor(
                    loss_function=f"Huber:delta={delta_h:.4f}", random_seed=42, thread_count=-1,
                    verbose=0, allow_writing_files=False, **hp
                ).fit(X_tr[idx1], y_tr_l[idx1, 0])
                p_in = np.expm1(np.clip(m_i.predict(X_tr[idx2]), lo_clip, hi_clip))
                sc_i = hitung_nse(y_tr[idx2, 0], np.maximum(p_in, 0.0))
                if sc_i > best_sc:
                    best_sc, best_hp = sc_i, hp

            pv = np.zeros((len(X_va), 3), dtype=float)
            for j in range(3):
                m_f = CatBoostRegressor(
                    loss_function=f"Huber:delta={delta_h:.4f}", random_seed=42, thread_count=-1,
                    verbose=0, allow_writing_files=False, **best_hp
                ).fit(X_tr, y_tr_l[:, j])
                pv[:, j] = np.maximum(np.expm1(np.clip(m_f.predict(X_va), lo_clip, hi_clip)), 0.0)

            oof_rows.append(pd.DataFrame({
                "tanggal": fva["tanggal"].values,
                "obs_h1": y_va[:, 0], "pred_h1": pv[:, 0],
                "obs_h2": y_va[:, 1], "pred_h2": pv[:, 1],
                "obs_h3": y_va[:, 2], "pred_h3": pv[:, 2],
            }))

        df_oof = pd.concat(oof_rows, ignore_index=True)
        df_oof.to_parquet(ROOT_V2 / "results" / "pred" / f"B3_CatBoost_Huber_fix_oof_{sk}.parquet", index=False)
        mt = metrik_lengkap_ganda(df_oof)
        res_out[f"Skenario_{sk}"] = {"deltas_sigma_residual": deltas_used, "metrik": mt}
        print(
            f"  [EXP_part182_fix | {sk}] delta_res={deltas_used} | 4-fold={mt['NSE_rata2_4fold']} | "
            f"OOF={mt['NSE_OOF_gabungan']} | PBIAS={mt['PBIAS_pct']:+.2f}% | RMSE_P90={mt['RMSE_P90_m3s']} | "
            f"MARE_P90={mt['MARE_P90_pct']}% | CSI={mt['CSI']} | ditolak={mt['ditolak_pbias']}",
            flush=True,
        )

    mA, mB = res_out["Skenario_A"]["metrik"], res_out["Skenario_B"]["metrik"]
    tambah_atau_perbarui_baris_registry(ROOT_V2, {
        "exp_id": "EXP_part182_fix", "blok": "Blok 3 (Perbaikan)", "status": "DITOLAK_PBIAS" if mA["ditolak_pbias"] else "SELESAI",
        "model": "CatBoost_FS2", "fitur": "FS2", "target": "log_Q", "loss": "Huber_sigma_residual", "window": "7",
        "waktu_terbit_prediksi": "18:00 WIB hari t (Skenario A utama); pembanding 07:00 WIB t+1 (Skenario B)",
        "hyperparameter_terbaik": json.dumps(res_out, ensure_ascii=False),
        "cv_NSE_h1_mean_std": mA["NSE_rata2_4fold"],
        "git_commit": git_c,
        "catatan": f"Perbaikan EXP_part182 (delta=1.35*sigma_res + l2_reg + clip) | A: 4fold={mA['NSE_rata2_4fold']} OOF={mA['NSE_OOF_gabungan']} PBIAS={mA['PBIAS_pct']:+.2f}% | B: OOF={mB['NSE_OOF_gabungan']}",
    })
    return res_out


def butir1_dan_3_nested_ensemble(cfg: Dict[str, Any], git_c: str) -> Dict[str, Any]:
    """
    Butir 1 & 3:
    - Muat SEMUA 147 OOF Blok 2; di dalam tiap fold luar f, pilih Top-7 keluarga model
      STRICTLY dari 3 fold lain (folds != f), lalu latih bobot ensemble di folds != f -> prediksi fold f.
    - Juga hitung metrik ganda (Rata-rata 4-Fold & OOF Gabungan) untuk Persistence, Ridge FS3, dan model terbaik.
    """
    print("\n=== BUTIR 1 & 3: ENSEMBLE BLOK 6 DENGAN PILIHAN ANGGOTA 100% NESTED ===", flush=True)
    pred_dir = ROOT_V2 / "results" / "pred"
    reg = pd.read_csv(ROOT_V2 / "results" / "registry.csv", dtype=str).fillna("")
    b2_rows = reg[reg["blok"].isin(["Blok 2", "Blok 2 (FS3)"]) & (reg["status"] == "SELESAI")].copy()

    def _fit_slsqp(X: np.ndarray, y: np.ndarray) -> np.ndarray:
        k = X.shape[1]
        res = minimize(
            lambda w: float(np.mean((X @ w - y) ** 2)),
            np.ones(k) / k, bounds=[(0.0, 1.0)] * k,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        return res.x if res.success else np.ones(k) / k

    out_all: Dict[str, Any] = {}
    for sk in ("A", "B"):
        # Muat persistence dari data harian DAS
        df_h = muat_data_dengan_hujan_das(cfg, sk, include_pda_2014=False)
        df_fs1, _ = bangun_fitur_fs(df_h, "FS1", jendela=7)
        folds_ref = buat_4fold_rolling_origin(df_fs1, cfg)
        pers_df = pd.concat([
            pd.DataFrame({"tanggal": fva["tanggal"].values, "obs_h1": fva["Q_t+1"].values, "pred_h1": fva["debit_t"].values})
            for _, _, fva in folds_ref
        ], ignore_index=True)
        pers_df["tanggal"] = pd.to_datetime(pers_df["tanggal"])

        # Muat semua OOF Blok 2 sejajar tanggal dengan pers_df
        base_dates = pers_df[["tanggal", "obs_h1"]].copy()
        t = base_dates["tanggal"]
        folds_arr = np.where(t <= pd.Timestamp("2018-09-30"), 1,
                    np.where(t <= pd.Timestamp("2019-09-30"), 2,
                    np.where(t <= pd.Timestamp("2020-09-30"), 3, 4)))
        musim_arr = t.dt.month.isin([11, 12, 1, 2, 3, 4]).astype(int).to_numpy()
        y_all = base_dates["obs_h1"].to_numpy(dtype=float)

        oof_mat: Dict[str, np.ndarray] = {}
        meta_exp: Dict[str, Tuple[str, str, str]] = {}
        for _, r in b2_rows.iterrows():
            eid = r["exp_id"]
            p_file = pred_dir / f"{eid}_oof_{sk}.parquet"
            if not p_file.exists():
                continue
            d_e = pd.read_parquet(p_file)[["tanggal", "pred_h1"]]
            d_e["tanggal"] = pd.to_datetime(d_e["tanggal"])
            m = pd.merge(base_dates[["tanggal"]], d_e, on="tanggal", how="left")
            if m["pred_h1"].isna().any():
                continue
            oof_mat[eid] = m["pred_h1"].to_numpy(dtype=float)
            meta_exp[eid] = (r["model"], r["fitur"], r["target"])

        # Pembanding resmi: Ridge FS3 (EXP_part_FS3_01) & model tunggal terbaik Blok 2 (EXP_part96 CatBoost FS2)
        ridge_df = base_dates.copy()
        ridge_df["pred_h1"] = oof_mat["EXP_part_FS3_01"]
        cb_df = base_dates.copy()
        cb_df["pred_h1"] = oof_mat["EXP_part96"]

        # Nested member selection: di tiap fold f, pilih konfigurasi terbaik tiap keluarga model pada (folds != f),
        # lalu ambil Top-7 keluarga model yang berbeda pada (folds != f)!
        ens_names = ["rata_rata", "median", "bobot_invers_MSE", "stacking_Ridge", "stacking_NNLS", "Super_Learner", "per_musim", "conformal_80_90"]
        preds_nested = {en: np.zeros(len(y_all), dtype=float) for en in ens_names}
        selected_per_fold = {}
        cov80, cov90, w80, w90 = [], [], [], []

        for f in (1, 2, 3, 4):
            tr = (folds_arr != f)
            va = (folds_arr == f)
            ytr = y_all[tr]

            # Pilih 1 konfigurasi terbaik per keluarga model strictly di folds != f
            best_by_fam: Dict[str, Tuple[float, str]] = {}
            for eid, arr in oof_mat.items():
                fam = meta_exp[eid][0]
                nse_tr = hitung_nse(ytr, arr[tr])
                if fam not in best_by_fam or nse_tr > best_by_fam[fam][0]:
                    best_by_fam[fam] = (nse_tr, eid)
            top7 = sorted(best_by_fam.items(), key=lambda kv: kv[1][0], reverse=True)[:7]
            sel_eids = [kv[1][1] for kv in top7]
            selected_per_fold[f"fold_{f}"] = [f"{kv[0]}({kv[1][1]}:{kv[1][0]:.4f})" for kv in top7]

            Xtr = np.column_stack([oof_mat[e][tr] for e in sel_eids])
            Xva = np.column_stack([oof_mat[e][va] for e in sel_eids])

            preds_nested["rata_rata"][va] = np.mean(Xva, axis=1)
            preds_nested["median"][va] = np.median(Xva, axis=1)

            mses = np.mean((Xtr - ytr.reshape(-1, 1)) ** 2, axis=0)
            w_inv = (1.0 / np.maximum(mses, 1e-6))
            w_inv /= np.sum(w_inv)
            preds_nested["bobot_invers_MSE"][va] = Xva @ w_inv

            rg_m = Ridge(alpha=50.0, random_state=42).fit(Xtr, ytr)
            preds_nested["stacking_Ridge"][va] = np.maximum(rg_m.predict(Xva), 0.0)

            w_nn, _ = nnls(Xtr, ytr)
            w_nn = w_nn / np.sum(w_nn) if np.sum(w_nn) > 0 else np.ones(7) / 7.0
            preds_nested["stacking_NNLS"][va] = np.maximum(Xva @ w_nn, 0.0)

            w_sl = _fit_slsqp(Xtr, ytr)
            p_sl_va = np.maximum(Xva @ w_sl, 0.0)
            preds_nested["Super_Learner"][va] = p_sl_va
            preds_nested["conformal_80_90"][va] = p_sl_va

            # Per musim
            pv_m = np.zeros(np.sum(va))
            for mv in (0, 1):
                w_mv = _fit_slsqp(Xtr[musim_arr[tr] == mv], ytr[musim_arr[tr] == mv])
                pv_m[musim_arr[va] == mv] = Xva[musim_arr[va] == mv] @ w_mv
            preds_nested["per_musim"][va] = np.maximum(pv_m, 0.0)

            # Conformal 80% & 90% strictly nested (residual Super_Learner di tr)
            p_sl_tr = np.maximum(Xtr @ w_sl, 0.0)
            res_abs = np.abs(ytr - p_sl_tr)
            r80, r90 = float(np.quantile(res_abs, 0.80)), float(np.quantile(res_abs, 0.90))
            lo80, hi80 = np.maximum(p_sl_va - r80, 0.0), p_sl_va + r80
            lo90, hi90 = np.maximum(p_sl_va - r90, 0.0), p_sl_va + r90
            cov80.append(float(np.mean((y_all[va] >= lo80) & (y_all[va] <= hi80))))
            cov90.append(float(np.mean((y_all[va] >= lo90) & (y_all[va] <= hi90))))
            w80.append(float(np.mean(hi80 - lo80)))
            w90.append(float(np.mean(hi90 - lo90)))

        ens_summary = {}
        for en in ens_names:
            d_e = base_dates.copy()
            d_e["pred_h1"] = preds_nested[en]
            mt = metrik_lengkap_ganda(d_e)
            bt = _bootstrap_delta_dan_p(
                pd.DataFrame({"tanggal": base_dates["tanggal"], "obs": y_all, "pred": preds_nested[en], "ridge": ridge_df["pred_h1"]}),
                "obs", "pred", "ridge", 14, 1000, 42,
            )
            ens_summary[en] = {"metrik": mt, "dNSE_OOF_vs_RidgeFS3": bt}
            if en == "conformal_80_90":
                ens_summary[en]["conformal"] = {
                    "cov80_pct": round(100.0 * float(np.mean(cov80)), 1), "lebar80_m3s": round(float(np.mean(w80)), 1),
                    "cov90_pct": round(100.0 * float(np.mean(cov90)), 1), "lebar90_m3s": round(float(np.mean(w90)), 1),
                }

        out_all[f"Skenario_{sk}"] = {
            "Persistence": metrik_lengkap_ganda(pers_df),
            "Ridge_FS3_resmi": metrik_lengkap_ganda(ridge_df),
            "CatBoost_FS2_terseleksi": metrik_lengkap_ganda(cb_df),
            "anggota_terpilih_per_fold_nested": selected_per_fold,
            "ensembles_nested": ens_summary,
        }
        print(f"  [{sk}] Persistence : 4fold={out_all[f'Skenario_{sk}']['Persistence']['NSE_rata2_4fold']} | OOF={out_all[f'Skenario_{sk}']['Persistence']['NSE_OOF_gabungan']}", flush=True)
        print(f"  [{sk}] Ridge FS3   : 4fold={out_all[f'Skenario_{sk}']['Ridge_FS3_resmi']['NSE_rata2_4fold']} | OOF={out_all[f'Skenario_{sk}']['Ridge_FS3_resmi']['NSE_OOF_gabungan']} | RMSE_P90={out_all[f'Skenario_{sk}']['Ridge_FS3_resmi']['RMSE_P90_m3s']}", flush=True)
        print(f"  [{sk}] CatBoost FS2: 4fold={out_all[f'Skenario_{sk}']['CatBoost_FS2_terseleksi']['NSE_rata2_4fold']} | OOF={out_all[f'Skenario_{sk}']['CatBoost_FS2_terseleksi']['NSE_OOF_gabungan']} | RMSE_P90={out_all[f'Skenario_{sk}']['CatBoost_FS2_terseleksi']['RMSE_P90_m3s']}", flush=True)
        sl = ens_summary["Super_Learner"]
        print(f"  [{sk}] SuperLearner (NESTED): 4fold={sl['metrik']['NSE_rata2_4fold']} | OOF={sl['metrik']['NSE_OOF_gabungan']} | dNSE_vs_Ridge={sl['dNSE_OOF_vs_RidgeFS3']['dNSE']:+.4f} CI{sl['dNSE_OOF_vs_RidgeFS3']['CI95']}", flush=True)

    return out_all


def butir5_skenarioB_3model(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Butir 5: Ulangi EXP_part276 & EXP_part280 pada Skenario B (hujan antara pembacaan terakhir
    hari t dan target t+1) untuk 3 model: Ridge Interaksi, CatBoost, dan MLP (5-seed).
    Tampilkan rentang antarmodel [min..max], n per sel, dan [EKSTRAP].
    """
    print("\n=== BUTIR 5: EXP_part280 SKENARIO B — 3 MODEL (RIDGE INTERAKSI, CATBOOST, MLP) ===", flush=True)
    dfB = muat_data_dengan_hujan_das(cfg, "B", include_pda_2014=False)
    df_s, _ = bangun_fitur_fs(dfB, "FS2", jendela=7)
    tr_s, _ = ambil_uji_lama(df_s, cfg)

    f5 = ["P_lag_0", "P_lag_1", "P_lag_2", "API_085", "Q_lag_0"]
    X5 = tr_s[f5].to_numpy(dtype=np.float32)
    dq = (tr_s["Q_t+1"].to_numpy() - tr_s["debit_t"].to_numpy()).astype(np.float32)
    q_arr = tr_s["debit_t"].to_numpy()
    p_arr = tr_s["P_lag_0"].to_numpy()
    med_api = float(np.median(tr_s["API_085"].to_numpy()))

    qp = [float(np.percentile(q_arr, p)) for p in (25, 50, 75, 90)]
    q_lvls = [(f"Q_P25 ({qp[0]:.1f})", qp[0]), (f"Q_P50 ({qp[1]:.1f})", qp[1]), (f"Q_P75 ({qp[2]:.1f})", qp[2]), (f"Q_P90 ({qp[3]:.1f})", qp[3])]
    mids = [0.5 * (qp[0] + qp[1]), 0.5 * (qp[1] + qp[2]), 0.5 * (qp[2] + qp[3])]
    q_edges = [(-1e9, mids[0]), (mids[0], mids[1]), (mids[1], mids[2]), (mids[2], 1e9)]
    p_grid = [0.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    p_bins = [("0mm", -0.1, 0.5), ("5mm", 2.5, 7.5), ("10mm", 7.5, 15.0), ("20mm", 15.0, 35.0), ("50mm", 35.0, 75.0), ("100mm", 75.0, 1e9)]

    # 1. Ridge Interaksi (P0*Q0, P0*API, P0^2)
    def _x_inter(arr5: np.ndarray) -> np.ndarray:
        p0, p1, p2, api, q0 = arr5[:, 0], arr5[:, 1], arr5[:, 2], arr5[:, 3], arr5[:, 4]
        return np.column_stack([p0, p1, p2, api, q0, p0 * q0, p0 * api, p0 ** 2])

    sc_rg = StandardScaler()
    rg = Ridge(alpha=10.0, random_state=42).fit(sc_rg.fit_transform(_x_inter(X5)), dq)

    # 2. CatBoost
    cb = CatBoostRegressor(iterations=300, depth=4, learning_rate=0.04, random_seed=42, verbose=0, allow_writing_files=False).fit(X5, dq)

    # 3. MLP (5-seed)
    idx1, idx2 = _split_inner_kronologis(len(X5), gap=3, frac_train=0.85)
    sc_m = StandardScaler()
    X1_s = sc_m.fit_transform(X5[idx1])
    X2_s = sc_m.transform(X5[idx2])
    y1_3 = np.repeat(dq[idx1].reshape(-1, 1), 3, axis=1)
    y2_3 = np.repeat(dq[idx2].reshape(-1, 1), 3, axis=1)
    mlps = []
    for s in SEEDS_5:
        net, _ = latih_neural_gpu(_MLPNet(5, 48, 0.15, 3), X1_s, y1_3, X2_s, y2_3, lr=1e-3, seed=s, max_epochs=55, patience=10)
        mlps.append(net)

    tbl: Dict[str, Dict[str, Any]] = {}
    for (qlbl, q0), (qlo, qhi) in zip(q_lvls, q_edges):
        tbl[qlbl] = {}
        mq = (q_arr > qlo) & (q_arr <= qhi)
        for p0, (plbl, plo, phi) in zip(p_grid, p_bins):
            n_c = int(np.sum(mq & (p_arr > plo) & (p_arr <= phi)))
            tag = " [EKSTRAP]" if n_c < 5 else (" [jarang]" if n_c < 15 else "")
            g5 = np.array([[p0, 0.0, 0.0, med_api, q0]], dtype=np.float32)
            v_rg = float(rg.predict(sc_rg.transform(_x_inter(g5)))[0])
            v_cb = float(cb.predict(g5)[0])
            with torch.no_grad():
                gx = torch.tensor(sc_m.transform(g5), dtype=torch.float32, device=DEVICE)
                v_mlp = float(np.mean([m(gx).cpu().numpy()[0, 0] for m in mlps]))
            vals = [v_rg, v_cb, v_mlp]
            tbl[qlbl][plbl] = {
                "rentang": f"[{min(vals):+.1f} .. {max(vals):+.1f}] (n={n_c}){tag}",
                "Ridge_Interaksi": round(v_rg, 1),
                "CatBoost": round(v_cb, 1),
                "MLP_5seed": round(v_mlp, 1),
                "n": n_c,
                "status": "EKSTRAP" if n_c < 5 else ("jarang" if n_c < 15 else "cukup"),
            }
        print(f"  {qlbl:<14}: " + " | ".join(f"{k}={v['rentang']}" for k, v in tbl[qlbl].items()), flush=True)
    return {"catatan": "Mode B — asosiasi model pada Skenario B (hujan 07:00 WIB t s.d. 07:00 WIB t+1), BUKAN operasional.", "tabel": tbl}


def main() -> None:
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    git_c = _git_commit_short(ROOT_V2.parent)

    r2 = butir2_perbaiki_catboost_huber(cfg, git_c)
    r13 = butir1_dan_3_nested_ensemble(cfg, git_c)
    r5 = butir5_skenarioB_3model(cfg)

    out_path = ROOT_V2 / "results" / "revisi_blok3_6_7.json"
    out_path.write_text(json.dumps({
        "butir2_EXP_part182_fix": r2,
        "butir1_3_metrik_ganda_dan_ensemble_nested": r13,
        "butir5_EXP_part280_skenarioB_3model": r5,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== REVISI BLOK 3/6/7 SELESAI -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
