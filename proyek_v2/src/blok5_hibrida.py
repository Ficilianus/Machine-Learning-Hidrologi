"""
Eksekutor Blok 5 Terbatas — Hibrida Fisika-ML (GR4J Residual, HBV Residual, & Dua-Rezim Gating)
===============================================================================================
- Model konseptual hidrologi:
  1. GR4J (Perrin et al., 2003 — 4 parameter X1, X2, X3, X4)
  2. HBV-Light (8 parameter FC, BETA, LP, K0, K1, K2, UZL, PERC)
  Catatan jujur: PET memakai klimatologi bulanan Cekungan Bandung (~3.8-4.6 mm/hari) karena
  ERA5-Land belum diunduh. Konversi mm/hari -> m3/s menggunakan luas DAS SRTM 30m = 1.746,1 km2.
- Kalibrasi parameter GR4J & HBV dilakukan STRICTLY di dalam setiap fold luar (hanya data latih fold,
  ZERO leakage ke fold validasi!).
- Residual (Q_obs - Q_fisika) diprediksi oleh 3 keluarga model: Ridge FS3, CatBoost FS2, MLP FS1 (5-seed).
- Dua-Rezim Gating: pakar rezim rendah/resesi vs pakar rezim tinggi/hujan digabung dengan gerbang
  probabilitas logistik kausal (Q(t), P(t), API) yang dilatih di dalam fold.
- Evaluasi pada Skenario A (utama) & B (pembanding), metrik ganda (Rata-rata 4-Fold & OOF Gabungan),
  metrik puncak lengkap (RMSE_P90, MARE_P90, Galat_Relatif_P90, POD/FAR/CSI, PBIAS, NSE_P90 pelengkap),
  serta ΔNSE + CI 95% vs pembanding resmi Ridge FS3.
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
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

ROOT_V2 = Path(__file__).resolve().parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok2_kompetisi import SEEDS_5, _split_inner_kronologis, bangun_fitur_fs
from src.data_pipeline import buat_4fold_rolling_origin, hash_array
from src.langkah2_3_blok1_das import _bootstrap_delta_dan_p, muat_data_dengan_hujan_das
from src.metrics import hitung_nse
from src.models_blok2 import DEVICE, _MLPNet, latih_neural_gpu
from src.registry import _git_commit_short, perbarui_baris_registry
from src.revisi_blok3_6_7 import metrik_lengkap_ganda

# Faktor konversi mm/hari -> m3/s untuk DAS Citarum Hulu (1746.1 km2)
MM_TO_M3S = (1746.1 * 1e6) / (1000.0 * 86400.0)  # ~ 20.2095 m3/s per mm/hari
# PET klimatologi bulanan Cekungan Bandung (mm/hari, Jan..Des)
PET_BULANAN = np.array([3.8, 3.9, 4.0, 4.0, 4.1, 4.2, 4.3, 4.6, 4.7, 4.5, 4.1, 3.9], dtype=float)


def simulasi_gr4j(P: np.ndarray, E: np.ndarray, params: Tuple[float, float, float, float]) -> np.ndarray:
    """Simulasi harian GR4J (Perrin et al., 2003), mengembalikan Q dalam m3/s."""
    x1, x2, x3, x4 = params
    x1 = max(x1, 10.0)
    x3 = max(x3, 5.0)
    x4 = max(x4, 0.5)
    n = len(P)

    # Unit hydrograph UH1 & UH2
    n1 = int(np.ceil(x4))
    n2 = int(np.ceil(2.0 * x4))
    t1 = np.arange(1, n1 + 1, dtype=float)
    sh1 = np.where(t1 < x4, (t1 / x4) ** 2.5, 1.0)
    uh1 = np.diff(np.concatenate([[0.0], sh1]))

    t2 = np.arange(1, n2 + 1, dtype=float)
    sh2 = np.where(t2 <= x4, 0.5 * (t2 / x4) ** 2.5, np.where(t2 < 2.0 * x4, 1.0 - 0.5 * (2.0 - t2 / x4) ** 2.5, 1.0))
    uh2 = np.diff(np.concatenate([[0.0], sh2]))

    S = 0.5 * x1
    R = 0.5 * x3
    pr_arr = np.zeros(n, dtype=float)

    for t in range(n):
        pt, et = float(P[t]), float(E[t])
        if pt >= et:
            pn = pt - et
            en = 0.0
            sr = S / x1
            th = np.tanh(pn / x1)
            ps = x1 * (1.0 - sr * sr) * th / (1.0 + sr * th)
            S = min(S + ps, x1)
            pr = pn - ps
        else:
            pn = 0.0
            en = et - pt
            sr = S / x1
            th = np.tanh(en / x1)
            es = S * (2.0 - sr) * th / (1.0 + (1.0 - sr) * th)
            S = max(S - es, 0.0)
            pr = 0.0
        perc = S * (1.0 - (1.0 + (4.0 * S / (9.0 * x1)) ** 4) ** (-0.25))
        S = max(S - perc, 0.0)
        pr_arr[t] = pr + perc

    q9 = np.convolve(0.9 * pr_arr, uh1)[:n]
    q1 = np.convolve(0.1 * pr_arr, uh2)[:n]
    q_mm = np.zeros(n, dtype=float)
    for t in range(n):
        f_ex = x2 * (R / x3) ** 3.5
        R = max(0.0, R + q9[t] + f_ex)
        qr = R * (1.0 - (1.0 + (R / x3) ** 4) ** (-0.25))
        R = max(0.0, R - qr)
        qd = max(0.0, q1[t] + f_ex)
        q_mm[t] = qr + qd
    return q_mm * MM_TO_M3S


def simulasi_hbv(P: np.ndarray, E: np.ndarray, params: Tuple[float, ...]) -> np.ndarray:
    """Simulasi harian HBV-Light 8 parameter, mengembalikan Q dalam m3/s."""
    fc, beta, lp, k0, k1, k2, uzl, perc = params
    fc = max(fc, 20.0)
    beta = np.clip(beta, 0.5, 6.0)
    lp = np.clip(lp, 0.1, 1.0)
    k0, k1, k2 = np.clip(k0, 0.05, 0.8), np.clip(k1, 0.01, 0.5), np.clip(k2, 0.001, 0.2)
    uzl, perc = max(uzl, 1.0), max(perc, 0.1)

    n = len(P)
    sm = 0.5 * fc
    suz = 10.0
    slz = 30.0
    q_mm = np.zeros(n, dtype=float)

    for t in range(n):
        pt, et = float(P[t]), float(E[t])
        rech = pt * ((sm / fc) ** beta)
        sm = sm + (pt - rech)
        if sm > fc:
            rech += (sm - fc)
            sm = fc
        ea = et * min(sm / (fc * lp), 1.0)
        sm = max(0.0, sm - ea)

        suz += rech
        p_down = min(suz, perc)
        suz -= p_down
        slz += p_down

        q0 = k0 * max(suz - uzl, 0.0)
        q1 = k1 * suz
        suz = max(0.0, suz - q0 - q1)
        q2 = k2 * slz
        slz = max(0.0, slz - q2)
        q_mm[t] = q0 + q1 + q2
    return q_mm * MM_TO_M3S


def kalibrasi_fisika(P: np.ndarray, E: np.ndarray, Q_obs: np.ndarray, idx_eval: np.ndarray, model_type: str) -> Tuple[float, ...]:
    """Kalibrasi GR4J atau HBV pada indeks latih (idx_eval) saja (warmup 90 hari pertama dilewati)."""
    valid = idx_eval[np.isfinite(Q_obs[idx_eval])]
    valid = valid[valid >= 90]

    if model_type == "GR4J":
        x0 = np.array([350.0, 0.0, 80.0, 1.8])
        bounds = [(50.0, 1500.0), (-5.0, 5.0), (10.0, 400.0), (0.6, 5.0)]
        def obj(th):
            q_sim = simulasi_gr4j(P, E, tuple(th))
            return 1.0 - hitung_nse(Q_obs[valid], q_sim[valid])
    else:
        x0 = np.array([250.0, 2.0, 0.6, 0.25, 0.10, 0.02, 20.0, 2.0])
        bounds = [(50.0, 800.0), (0.8, 5.0), (0.2, 0.95), (0.05, 0.7), (0.01, 0.4), (0.002, 0.15), (5.0, 80.0), (0.2, 10.0)]
        def obj(th):
            q_sim = simulasi_hbv(P, E, tuple(th))
            return 1.0 - hitung_nse(Q_obs[valid], q_sim[valid])

    res = minimize(obj, x0, method="Powell", bounds=bounds, options={"maxiter": 60, "ftol": 1e-3})
    return tuple(float(v) for v in res.x)


def _fit_pred_ml_residual(
    mdl_name: str, X_tr: np.ndarray, res_tr: np.ndarray, X_va: np.ndarray
) -> np.ndarray:
    """Melatih ML pada residual 1D (Q_obs(t+1) - Q_fisika(t+1))."""
    if mdl_name == "Ridge":
        sc = StandardScaler()
        idx1, idx2 = _split_inner_kronologis(len(X_tr), gap=3, frac_train=0.82)
        best_a, best_l = 50.0, 1e18
        X1s, X2s = sc.fit_transform(X_tr[idx1]), sc.transform(X_tr[idx2])
        for a in (10.0, 50.0, 200.0):
            p2 = Ridge(alpha=a).fit(X1s, res_tr[idx1]).predict(X2s)
            mse = float(np.mean((res_tr[idx2] - p2) ** 2))
            if mse < best_l:
                best_l, best_a = mse, a
        sc_f = StandardScaler()
        return Ridge(alpha=best_a).fit(sc_f.fit_transform(X_tr), res_tr).predict(sc_f.transform(X_va))

    if mdl_name == "CatBoost":
        m = CatBoostRegressor(iterations=300, depth=5, learning_rate=0.04, random_seed=42, thread_count=-1, verbose=0, allow_writing_files=False)
        m.fit(X_tr, res_tr)
        return m.predict(X_va)

    if mdl_name == "MLP":
        idx1, idx2 = _split_inner_kronologis(len(X_tr), gap=3, frac_train=0.82)
        sc = StandardScaler()
        X1s, X2s, Xvas = sc.fit_transform(X_tr[idx1]), sc.transform(X_tr[idx2]), sc.transform(X_va)
        y1 = np.repeat(res_tr[idx1].reshape(-1, 1), 3, axis=1)
        y2 = np.repeat(res_tr[idx2].reshape(-1, 1), 3, axis=1)
        preds = []
        for s in SEEDS_5:
            net, _ = latih_neural_gpu(_MLPNet(X_tr.shape[1], 48, 0.15, 3), X1s, y1, X2s, y2, lr=1e-3, seed=s, max_epochs=50, patience=9)
            with torch.no_grad():
                preds.append(net(torch.tensor(Xvas, dtype=torch.float32, device=DEVICE)).cpu().numpy()[:, 0])
        return np.mean(preds, axis=0)
    raise ValueError(mdl_name)


def jalankan_blok5_terbatas() -> None:
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    git_c = _git_commit_short(ROOT_V2.parent)

    print("=== BLOK 5 TERBATAS: GR4J RESIDUAL, HBV RESIDUAL, & DUA-REZIM GATING ===", flush=True)
    hasil_all: Dict[str, Any] = {"Skenario_A": {}, "Skenario_B": {}}
    pred_dir = ROOT_V2 / "results" / "pred"

    for sk in ("A", "B"):
        df_h = muat_data_dengan_hujan_das(cfg, sk, include_pda_2014=False)
        P_all = df_h["hujan_ffill"].fillna(0.0).to_numpy(dtype=float)
        E_all = PET_BULANAN[pd.to_datetime(df_h["tanggal"]).dt.month.to_numpy() - 1]
        Q_all = df_h["debit_target"].to_numpy(dtype=float)
        tgl_all = pd.to_datetime(df_h["tanggal"]).to_numpy()

        # Siapkan fitur FS3 (Ridge), FS2 (CatBoost), FS1 (MLP)
        fs_map = {
            "Ridge": bangun_fitur_fs(df_h, "FS3", 7),
            "CatBoost": bangun_fitur_fs(df_h, "FS2", 7),
            "MLP": bangun_fitur_fs(df_h, "FS1", 7),
        }
        # Muat Ridge FS3 resmi OOF untuk perbandingan CI 95%
        df_r3 = pd.read_parquet(pred_dir / f"EXP_part_FS3_01_oof_{sk}.parquet")[["tanggal", "obs_h1", "pred_h1"]]
        df_r3["tanggal"] = pd.to_datetime(df_r3["tanggal"])

        # 1. & 2. GR4J & HBV murni + Residual (Ridge, CatBoost, MLP)
        for fis in ("GR4J", "HBV"):
            # Kalibrasi fisika strictly di dalam tiap fold luar -> simpan Q_fis(t+1) untuk fold validasi & latih
            folds_base = buat_4fold_rolling_origin(fs_map["Ridge"][0], cfg)
            oof_fis_murni = []
            oof_res_ml: Dict[str, List[pd.DataFrame]] = {"Ridge": [], "CatBoost": [], "MLP": []}

            for fid, ftr_r, fva_r in folds_base:
                t_max_tr = pd.to_datetime(ftr_r["tanggal"]).max()
                idx_tr_h = np.where(tgl_all <= np.datetime64(t_max_tr))[0]
                th = kalibrasi_fisika(P_all, E_all, Q_all, idx_tr_h, fis)
                q_sim_full = simulasi_gr4j(P_all, E_all, th) if fis == "GR4J" else simulasi_hbv(P_all, E_all, th)
                # Map tanggal t -> Q_fis(t+1) (kausal: hujan s.d. hari t memprediksi Q(t+1), shift -1 karena P(t) menggerakkan Q(t+1)!)
                # Catatan: simulasi_gr4j[t] memakai P[0..t]; untuk target Q_t+1, kita pakai q_sim_full[t] (hujan s.d. t, 100% kausal!)
                qsim_map = pd.Series(q_sim_full, index=pd.to_datetime(df_h["tanggal"]))

                oof_fis_murni.append(pd.DataFrame({
                    "tanggal": fva_r["tanggal"].values,
                    "obs_h1": fva_r["Q_t+1"].values,
                    "pred_h1": qsim_map.reindex(pd.to_datetime(fva_r["tanggal"])).to_numpy(),
                }))

                for mdl_name in ("Ridge", "CatBoost", "MLP"):
                    df_m, feats_m = fs_map[mdl_name]
                    fl_m = buat_4fold_rolling_origin(df_m, cfg)[fid - 1]
                    _, ftr_m, fva_m = fl_m
                    q_fis_tr = qsim_map.reindex(pd.to_datetime(ftr_m["tanggal"])).to_numpy()
                    q_fis_va = qsim_map.reindex(pd.to_datetime(fva_m["tanggal"])).to_numpy()

                    # Tambahkan Q_fisika sebagai fitur bantu kausal + latih residual Q_obs - Q_fisika
                    Xtr = np.column_stack([ftr_m[feats_m].to_numpy(dtype=np.float32), q_fis_tr.astype(np.float32)])
                    Xva = np.column_stack([fva_m[feats_m].to_numpy(dtype=np.float32), q_fis_va.astype(np.float32)])
                    res_tr = ftr_m["Q_t+1"].to_numpy(dtype=float) - q_fis_tr
                    res_hat = _fit_pred_ml_residual(mdl_name, Xtr, res_tr, Xva)
                    p_va = np.maximum(q_fis_va + res_hat, 0.0)
                    oof_res_ml[mdl_name].append(pd.DataFrame({
                        "tanggal": fva_m["tanggal"].values,
                        "obs_h1": fva_m["Q_t+1"].values,
                        "pred_h1": p_va,
                    }))

            df_fm = pd.concat(oof_fis_murni, ignore_index=True)
            hasil_all[f"Skenario_{sk}"][f"{fis}_murni"] = {"metrik": metrik_lengkap_ganda(df_fm)}
            print(f"  [{sk}] {fis}_murni       | 4fold={hasil_all[f'Skenario_{sk}'][f'{fis}_murni']['metrik']['NSE_rata2_4fold']} | OOF={hasil_all[f'Skenario_{sk}'][f'{fis}_murni']['metrik']['NSE_OOF_gabungan']}", flush=True)

            for mdl_name in ("Ridge", "CatBoost", "MLP"):
                df_o = pd.concat(oof_res_ml[mdl_name], ignore_index=True)
                df_o["tanggal"] = pd.to_datetime(df_o["tanggal"])
                mt = metrik_lengkap_ganda(df_o)
                mdf = pd.merge(df_o, df_r3[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_r3"))
                bt = _bootstrap_delta_dan_p(mdf, "obs_h1", "pred_h1", "pred_h1_r3", 14, 1000, 42)
                key = f"residual_{fis}_{mdl_name}"
                hasil_all[f"Skenario_{sk}"][key] = {"metrik": mt, "dNSE_OOF_vs_RidgeFS3": bt}
                print(
                    f"  [{sk}] {key:<22} | 4fold={mt['NSE_rata2_4fold']} | OOF={mt['NSE_OOF_gabungan']} | "
                    f"RMSE_P90={mt['RMSE_P90_m3s']} PBIAS={mt['PBIAS_pct']:+.2f}% | dR={bt['dNSE']:+.4f} CI{bt['CI95']}",
                    flush=True,
                )

        # 3. Dua-Rezim Gating (pakar rezim rendah/resesi vs pakar rezim tinggi/hujan, gerbang logistik kausal)
        for mdl_name in ("Ridge", "CatBoost", "MLP"):
            df_m, feats_m = fs_map[mdl_name]
            folds_m = buat_4fold_rolling_origin(df_m, cfg)
            oof_g = []
            for fid, ftr, fva in folds_m:
                Xtr = ftr[feats_m].to_numpy(dtype=np.float32)
                Xva = fva[feats_m].to_numpy(dtype=np.float32)
                qtr, qva = ftr["debit_t"].to_numpy(), fva["debit_t"].to_numpy()
                ytr, yva = ftr["Q_t+1"].to_numpy(), fva["Q_t+1"].to_numpy()
                ytr_lr = np.log(np.maximum(ytr, 1e-6) / np.maximum(qtr, 1e-6))

                # Definisi 2 rezim secara kausal dari data latih: rezim tinggi/basah = Q(t) > median OR P(t) > 5 mm
                q_med = float(np.median(qtr))
                r_tr = ((qtr > q_med) | (ftr["P_lag_0"].to_numpy() > 5.0)).astype(int)
                g_cols = ["Q_lag_0", "P_lag_0", "API_085", "dQ_1"]
                sc_g = StandardScaler()
                gate = LogisticRegression(C=1.0, random_state=42).fit(sc_g.fit_transform(ftr[g_cols].to_numpy()), r_tr)
                p_high = gate.predict_proba(sc_g.transform(fva[g_cols].to_numpy()))[:, 1]

                # Latih 2 pakar (rezim 0 = rendah/kering, rezim 1 = tinggi/basah) pada target log_rasio
                p_exp = {}
                for rv in (0, 1):
                    m_rv = (r_tr == rv)
                    lr_hat = _fit_pred_ml_residual(mdl_name, Xtr[m_rv], ytr_lr[m_rv], Xva)
                    p_exp[rv] = np.maximum(qva * np.exp(np.clip(lr_hat, -5.0, 5.0)), 0.0)
                p_va = (1.0 - p_high) * p_exp[0] + p_high * p_exp[1]
                oof_g.append(pd.DataFrame({"tanggal": fva["tanggal"].values, "obs_h1": yva, "pred_h1": p_va}))

            df_og = pd.concat(oof_g, ignore_index=True)
            df_og["tanggal"] = pd.to_datetime(df_og["tanggal"])
            mt = metrik_lengkap_ganda(df_og)
            mdf = pd.merge(df_og, df_r3[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_r3"))
            bt = _bootstrap_delta_dan_p(mdf, "obs_h1", "pred_h1", "pred_h1_r3", 14, 1000, 42)
            key = f"gating_2rezim_{mdl_name}"
            hasil_all[f"Skenario_{sk}"][key] = {"metrik": mt, "dNSE_OOF_vs_RidgeFS3": bt}
            print(
                f"  [{sk}] {key:<22} | 4fold={mt['NSE_rata2_4fold']} | OOF={mt['NSE_OOF_gabungan']} | "
                f"RMSE_P90={mt['RMSE_P90_m3s']} PBIAS={mt['PBIAS_pct']:+.2f}% | dR={bt['dNSE']:+.4f} CI{bt['CI95']}",
                flush=True,
            )

    # Perbarui registry.csv untuk Blok 5 terbatas (EXP_part247..249 GR4J, 251..253 HBV, 259..261 Gating)
    reg_map = [
        ("EXP_part247", "residual_GR4J_Ridge"), ("EXP_part248", "residual_GR4J_CatBoost"), ("EXP_part249", "residual_GR4J_MLP"),
        ("EXP_part251", "residual_HBV_Ridge"), ("EXP_part252", "residual_HBV_CatBoost"), ("EXP_part253", "residual_HBV_MLP"),
        ("EXP_part259", "gating_2rezim_Ridge"), ("EXP_part260", "gating_2rezim_CatBoost"), ("EXP_part261", "gating_2rezim_MLP"),
    ]
    for eid, key in reg_map:
        mA = hasil_all["Skenario_A"][key]["metrik"]
        mB = hasil_all["Skenario_B"][key]["metrik"]
        perbarui_baris_registry(ROOT_V2, eid, {
            "status": "SELESAI",
            "waktu_terbit_prediksi": "18:00 WIB hari t (Skenario A utama); pembanding 07:00 WIB t+1 (Skenario B)",
            "cv_NSE_h1_mean_std": mA["NSE_rata2_4fold"],
            "hyperparameter_terbaik": json.dumps({"A": mA, "B": mB}, ensure_ascii=False),
            "git_commit": git_c,
            "catatan": f"Blok 5 {key} | A: 4fold={mA['NSE_rata2_4fold']} OOF={mA['NSE_OOF_gabungan']} | B: OOF={mB['NSE_OOF_gabungan']}",
        })

    out_path = ROOT_V2 / "results" / "blok5_ringkasan.json"
    out_path.write_text(json.dumps({"status": "BLOK 5 TERBATAS SELESAI", "hasil": hasil_all}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== BLOK 5 TERBATAS SELESAI -> {out_path} ===", flush=True)


if __name__ == "__main__":
    jalankan_blok5_terbatas()
