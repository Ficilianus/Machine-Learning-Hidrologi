"""
Eksekutor Blok 1 — Ablasi Preprocessing (EXP_part13 s.d. EXP_part42) pada Dual-Shift
(shift=+1 UTAMA aman & shift=0 BERSYARAT) + CV L07_re..L39_re + Tabel L14_re & L15_re.

Pemilihan preprocessing HANYA dari 4-fold rolling-origin CV (tanpa mengintip uji).
Tidak ada fallback diam-diam.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import RobustScaler, StandardScaler
from xgboost import XGBRegressor

from src.blok0_audit import _SeqModel, _latih_nn_dengan_history
from src.data_pipeline import (
    ambil_uji_lama,
    bangun_fitur_f2_kausal,
    buat_4fold_rolling_origin,
    hash_array,
    hash_dataframe,
    hitung_api_kausal,
    muat_data_harian_kausal,
)
from src.metrics import block_bootstrap_sejajar_tanggal, evaluasi_horizon, hitung_nse
from src.registry import _git_commit_short, perbarui_baris_registry


def _bangun_fitur_varian(
    df_h: pd.DataFrame,
    varian: str,
    gpm_shift: int,
    jendela: int = 7,
) -> Tuple[pd.DataFrame, List[str], Optional[pd.Series]]:
    """
    Membangun fitur kausal murni untuk masing-masing varian Blok 1.
    Mengembalikan (df_fitur, daftar_fitur, bobot_sampel_opsional).
    """
    df_base, feats = bangun_fitur_f2_kausal(df_h, jendela=jendela, gpm_shift=gpm_shift, pakai_hujan=True)
    df = df_base.copy()
    feats_out = list(feats)
    sample_weight_col = None

    p_eff = df_h["hujan_ffill"].shift(gpm_shift) if gpm_shift != 0 else df_h["hujan_ffill"]
    # Peta cepat berdasar tanggal
    df_aux = pd.DataFrame({
        "tanggal": df_h["tanggal"],
        "H_lag_1": df_h["muka_air_ffill"].shift(1),
        "H_lag_2": df_h["muka_air_ffill"].shift(2),
        "API_080": hitung_api_kausal(p_eff, 0.80),
        "API_090": hitung_api_kausal(p_eff, 0.90),
        "API_095": hitung_api_kausal(p_eff, 0.95),
        "P_sum_5": p_eff.rolling(5, min_periods=5).sum(),
        "Q_min_7": df_h["debit_ffill"].rolling(7, min_periods=7).min(),
        "Q_max_7": df_h["debit_ffill"].rolling(7, min_periods=7).max(),
        "Q_resesi": df_h["debit_ffill"] / np.maximum(df_h["debit_ffill"].shift(1), 1e-6),
    })
    df = pd.merge(df, df_aux, on="tanggal", how="left")

    if varian == "a_baseline":
        pass
    elif varian == "d_flag_lengkung":
        # Flag kualitas tahun menyimpang (2017, 2018, 2021) + bobot lebih rendah (0.5)
        yr = pd.to_datetime(df["tanggal"]).dt.year
        df["flag_lengkung_ragu"] = yr.isin([2017, 2018, 2021]).astype(float)
        feats_out.append("flag_lengkung_ragu")
        sample_weight_col = np.where(df["flag_lengkung_ragu"].to_numpy() > 0.5, 0.5, 1.0)
    elif varian == "e_tma_lag":
        feats_out.extend(["H_lag_1", "H_lag_2"])
    elif varian == "f_log1p_robust":
        for c in list(feats_out):
            if c.startswith("P_") or c.startswith("Pmax_") or c.startswith("API"):
                df[c] = np.log1p(np.maximum(df[c], 0.0))
    elif varian == "g_antecedent_lengkap":
        feats_out.extend(["API_080", "API_090", "API_095", "P_sum_5", "Q_min_7", "Q_max_7", "Q_resesi"])
    elif varian == "h_musim_enso":
        # Catatan jujur: data ENSO/IOD tidak tersedia lokal -> hanya fitur musim kalender
        tgl = pd.to_datetime(df["tanggal"])
        doy = tgl.dt.dayofyear.to_numpy(dtype=float)
        df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
        df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)
        df["ind_musim_hujan"] = tgl.dt.month.isin([11, 12, 1, 2, 3, 4]).astype(float)
        feats_out.extend(["sin_doy", "cos_doy", "ind_musim_hujan"])
    else:
        raise ValueError(f"Varian tidak dikenal: {varian}")

    wajib = feats_out + ["debit_t", "Q_t+1", "Q_t+2", "Q_t+3"]
    mask_ok = df[wajib].notna().all(axis=1)
    df_clean = df.loc[mask_ok].reset_index(drop=True)
    w_out = pd.Series(sample_weight_col[mask_ok.to_numpy()], index=df_clean.index) if sample_weight_col is not None else None
    return df_clean, feats_out, w_out


def _jalankan_cv_model(
    df_f: pd.DataFrame,
    feats: List[str],
    w_ser: Optional[pd.Series],
    model_name: str,
    varian: str,
    cfg: Dict[str, Any],
    root_v2: Path,
    exp_id: str,
) -> Tuple[pd.DataFrame, Dict[int, List[float]], np.ndarray, List[Dict[str, float]]]:
    """Menjalankan 4-fold rolling-origin CV + uji lama (target log_rasio, kembali ke m3/s)."""
    tcols = ["Q_t+1", "Q_t+2", "Q_t+3"]
    folds = buat_4fold_rolling_origin(df_f, cfg)
    tr_u, te_u = ambil_uji_lama(df_f, cfg)
    use_robust = (varian == "f_log1p_robust")

    def _fit_pred(df_tr: pd.DataFrame, df_te: pd.DataFrame, fold_tag: int) -> np.ndarray:
        q_tr = df_tr["debit_t"].to_numpy()
        q_te = df_te["debit_t"].to_numpy()
        y_tr_lr = np.log(np.maximum(df_tr[tcols].to_numpy(), 1e-6) / np.maximum(q_tr.reshape(-1, 1), 1e-6))
        X_tr_raw = df_tr[feats].to_numpy()
        X_te_raw = df_te[feats].to_numpy()
        w_tr = w_ser.loc[df_tr.index].to_numpy() if w_ser is not None else None

        scaler = RobustScaler() if use_robust else StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_raw)
        X_te_s = scaler.transform(X_te_raw)

        if model_name == "Ridge":
            rg = Ridge(alpha=10.0, random_state=42)
            rg.fit(X_tr_s, y_tr_lr, sample_weight=w_tr)
            p_lr = rg.predict(X_te_s)
        elif model_name == "LightGBM":
            lgb = MultiOutputRegressor(LGBMRegressor(n_estimators=250, num_leaves=15, learning_rate=0.04, subsample=0.8, random_state=42, verbose=-1))
            if w_tr is not None:
                lgb.fit(X_tr_raw, y_tr_lr, sample_weight=w_tr)
            else:
                lgb.fit(X_tr_raw, y_tr_lr)
            p_lr = lgb.predict(X_te_raw)
        elif model_name == "LSTM":
            # Bentuk input 3D (N, 1, F) atau sekuens ringan untuk kecepatan 1-seed pencarian Blok 1
            cut = int(len(X_tr_s) * 0.85)
            Xtr3 = X_tr_s[:cut][:, None, :]
            Xva3 = X_tr_s[cut:][:, None, :]
            Xte3 = X_te_s[:, None, :]
            m = _latih_nn_dengan_history(
                _SeqModel("lstm", X_tr_s.shape[1], hidden=32, out_dim=3, dropout=0.2),
                Xtr3, y_tr_lr[:cut], Xva3, y_tr_lr[cut:],
                root_v2 / "results" / "history" / f"{exp_id}_f{fold_tag}_s42.csv",
                seed=42, lr=1e-3, max_epochs=80, patience=15, batch_size=32,
            )
            with torch.no_grad():
                p_lr = m(torch.tensor(Xte3, dtype=torch.float32)).numpy()
        else:
            raise ValueError(f"Model tidak dikenal: {model_name}")

        return np.maximum(q_te.reshape(-1, 1) * np.exp(np.clip(p_lr, -5.0, 5.0)), 0.0)

    oof_dfs = []
    fold_nses: Dict[int, List[float]] = {1: [], 2: [], 3: []}
    for fid, ftr, fva in folds:
        pv = _fit_pred(ftr, fva, fid)
        for j, h in enumerate((1, 2, 3)):
            fold_nses[h].append(hitung_nse(fva[tcols[j]].to_numpy(), pv[:, j]))
        oof_dfs.append(pd.DataFrame({
            "tanggal": fva["tanggal"].values,
            "obs_h1": fva["Q_t+1"].values, "pred_h1": pv[:, 0],
            "obs_h2": fva["Q_t+2"].values, "pred_h2": pv[:, 1],
            "obs_h3": fva["Q_t+3"].values, "pred_h3": pv[:, 2],
        }))
    df_oof = pd.concat(oof_dfs, ignore_index=True)

    p_te = _fit_pred(tr_u, te_u, 0)
    p90 = float(np.percentile(tr_u["debit_t"].to_numpy(), 90))
    q_te = te_u["debit_t"].to_numpy()
    m_uji = [evaluasi_horizon(te_u[tcols[j]].to_numpy(), p_te[:, j], q_te, p90) for j in range(3)]
    return df_oof, fold_nses, p_te, m_uji


def jalankan_blok1(cfg: Dict[str, Any], root_v2: Path) -> Dict[str, Any]:
    df_h = muat_data_harian_kausal(cfg, include_pda_2014=False)
    h_data = hash_dataframe(df_h)
    git_c = _git_commit_short(root_v2.parent)
    tcols = ["Q_t+1", "Q_t+2", "Q_t+3"]

    # Peta ID Blok 1 yang aktif (6 varian x 3 model = 18 eksperimen)
    aktif_specs = [
        ("a_baseline", ["EXP_part13", "EXP_part14", "EXP_part15"]),
        ("d_flag_lengkung", ["EXP_part22", "EXP_part23", "EXP_part24"]),
        ("e_tma_lag", ["EXP_part25", "EXP_part26", "EXP_part27"]),
        ("f_log1p_robust", ["EXP_part28", "EXP_part29", "EXP_part30"]),
        ("g_antecedent_lengkap", ["EXP_part31", "EXP_part32", "EXP_part33"]),
        ("h_musim_enso", ["EXP_part34", "EXP_part35", "EXP_part36"]),
    ]
    models_b1 = ["Ridge", "LightGBM", "LSTM"]

    oof_store: Dict[Tuple[int, str, str], pd.DataFrame] = {}
    hasil_b1: Dict[str, Any] = {"shift_+1_utama": {}, "shift_0_bersyarat": {}}

    print("=== BLOK 1: ABLASI PREPROCESSING (shift=+1 UTAMA & shift=0 BERSYARAT) ===")
    for varian, exp_ids in aktif_specs:
        for mdl_name, eid in zip(models_b1, exp_ids):
            t0 = time.time()
            res_per_shift = {}
            for sh, sh_key in [(1, "shift_+1_utama"), (0, "shift_0_bersyarat")]:
                df_f, feats, w_ser = _bangun_fitur_varian(df_h, varian, gpm_shift=sh, jendela=7)
                df_oof, fold_nses, p_te, m_uji = _jalankan_cv_model(df_f, feats, w_ser, mdl_name, varian, cfg, root_v2, f"{eid}_sh{sh}")
                oof_store[(sh, mdl_name, varian)] = df_oof

                # Hitung dNSE & CI 95% terhadap a_baseline (model & shift sama) per horizon
                deltas = {}
                if varian != "a_baseline":
                    base_oof = oof_store[(sh, mdl_name, "a_baseline")]
                    for h in (1, 2, 3):
                        m_df = pd.merge(
                            df_oof[["tanggal", f"obs_h{h}", f"pred_h{h}"]],
                            base_oof[["tanggal", f"pred_h{h}"]],
                            on="tanggal", suffixes=("", "_base"),
                        )
                        bt = block_bootstrap_sejajar_tanggal(m_df, f"obs_h{h}", f"pred_h{h}", f"pred_h{h}_base", block_hari=14, n_boot=1000, seed=42)
                        deltas[f"h{h}"] = {"dNSE": round(bt["dNSE_mean"], 4), "CI95": [round(bt["dNSE_CI95_lo"], 4), round(bt["dNSE_CI95_hi"], 4)], "nyata": bt["nyata_berbeda"]}

                res_per_shift[sh_key] = {
                    "cv_h1": f"{np.mean(fold_nses[1]):.4f} +- {np.std(fold_nses[1]):.4f}",
                    "cv_h2": f"{np.mean(fold_nses[2]):.4f} +- {np.std(fold_nses[2]):.4f}",
                    "cv_h3": f"{np.mean(fold_nses[3]):.4f} +- {np.std(fold_nses[3]):.4f}",
                    "uji_lama_h1": round(m_uji[0]["NSE"], 4),
                    "deltas_vs_base": deltas,
                    "p_te": p_te,
                    "m_uji": m_uji,
                    "n_tot": len(df_f),
                }
                hasil_b1[sh_key][f"{eid}_{mdl_name}_{varian}"] = {k: v for k, v in res_per_shift[sh_key].items() if k not in {"p_te", "m_uji"}}

            # Catat shift=+1 (UTAMA) sebagai kolom utama registry + sertakan shift=0 (bersyarat) di JSON
            r1 = res_per_shift["shift_+1_utama"]
            r0 = res_per_shift["shift_0_bersyarat"]
            hp_log = {
                "varian": varian,
                "shift_utama": "+1 (hujan s.d. t-1, aman)",
                "delta_vs_base_sh1": r1["deltas_vs_base"],
                "shift_0_bersyarat": {"cv_h1": r0["cv_h1"], "cv_h2": r0["cv_h2"], "cv_h3": r0["cv_h3"], "delta_vs_base": r0["deltas_vs_base"]},
                "catatan_hindcast": "IMERG Final Run terlambat ~3.5 bulan (hindcast)",
            }
            perbarui_baris_registry(root_v2, eid, {
                "status": "SELESAI",
                "hyperparameter_terbaik": json.dumps(hp_log, ensure_ascii=False),
                "cv_NSE_h1_mean_std": r1["cv_h1"],
                "cv_NSE_h2_mean_std": r1["cv_h2"],
                "cv_NSE_h3_mean_std": r1["cv_h3"],
                "uji_lama_NSE_h1": f"{r1['m_uji'][0]['NSE']:.4f}",
                "uji_lama_NSE_h2": f"{r1['m_uji'][1]['NSE']:.4f}",
                "uji_lama_NSE_h3": f"{r1['m_uji'][2]['NSE']:.4f}",
                "uji_lama_KGE_h1": f"{r1['m_uji'][0]['KGE']:.4f}",
                "uji_lama_RMSE_h1": f"{r1['m_uji'][0]['RMSE']:.2f}",
                "uji_lama_PBIAS_h1": f"{r1['m_uji'][0]['PBIAS']:.2f}",
                "uji_lama_PI_h1": f"{r1['m_uji'][0]['PI']:.4f}",
                "durasi_detik": round(time.time() - t0, 2),
                "hash_data": h_data,
                "hash_prediksi": hash_array(r1["p_te"]),
                "git_commit": git_c,
                "catatan": f"Blok 1 {varian} | Utama shift=+1 (CV h1={r1['cv_h1']}) | Bersyarat shift=0 (CV h1={r0['cv_h1']})",
            })
            print(f"[{eid}] {mdl_name:<8} | {varian:<20} | sh+1 CV_h1={r1['cv_h1']} | sh0 CV_h1={r0['cv_h1']}")
            if r1["deltas_vs_base"]:
                d1 = r1["deltas_vs_base"]["h1"]
                d0 = r0["deltas_vs_base"]["h1"]
                print(f"    -> dNSE h1 vs base: sh+1={d1['dNSE']:+.4f} CI{d1['CI95']} | sh0={d0['dNSE']:+.4f} CI{d0['CI95']}")

    # ==========================================================================
    # BUTIR 3: 4-Fold CV untuk EXP_L07_re..L39_re & Tabel L14_re / L15_re (Dual-Shift + CI)
    # ==========================================================================
    print("\n=== BUTIR 3: 4-Fold CV (shift=+1 UTAMA & shift=0 BERSYARAT) untuk Tabel L14_re & L15_re ===")
    l14_l15_out: Dict[str, Any] = {}
    for sh, sh_lbl in [(1, "shift_+1_utama"), (0, "shift_0_bersyarat")]:
        df_s, _ = bangun_fitur_f2_kausal(df_h, jendela=7, gpm_shift=sh, pakai_hujan=True)
        tr_s, _ = ambil_uji_lama(df_s, cfg)
        f14 = ["P_lag_0", "P_lag_1", "P_lag_2", "API_085", "Q_lag_0"]
        dq_h1 = tr_s["Q_t+1"].to_numpy() - tr_s["debit_t"].to_numpy()

        # L14_re: Koefisien kenaikan dQ per 10 mm hujan per kelas Q awal (Rendah <=P33, Sedang P33-P67, Tinggi >P67) + CI bootstrap
        q_p33, q_p67 = np.percentile(tr_s["debit_t"].to_numpy(), [33.3, 66.7])
        kelas_masks = {
            "Semua": np.ones(len(tr_s), dtype=bool),
            f"Rendah (<={q_p33:.1f})": tr_s["debit_t"].to_numpy() <= q_p33,
            f"Sedang ({q_p33:.1f}-{q_p67:.1f})": (tr_s["debit_t"].to_numpy() > q_p33) & (tr_s["debit_t"].to_numpy() <= q_p67),
            f"Tinggi (>{q_p67:.1f})": tr_s["debit_t"].to_numpy() > q_p67,
        }
        rng = np.random.default_rng(42)
        l14_tbl = {}
        for k_name, km in kelas_masks.items():
            sub_X = tr_s.loc[km, f14].to_numpy()
            sub_y = dq_h1[km]
            ols = LinearRegression().fit(sub_X, sub_y)
            # Bootstrap 500 ulangan untuk CI 95% koefisien P_lag_0 per 10 mm
            c0_boot = []
            for _ in range(500):
                idx_b = rng.integers(0, len(sub_y), size=len(sub_y))
                c0_boot.append(LinearRegression().fit(sub_X[idx_b], sub_y[idx_b]).coef_[0] * 10.0)
            l14_tbl[k_name] = {
                "n": int(km.sum()),
                "dQ_per10mm_P0": round(float(ols.coef_[0] * 10.0), 2),
                "CI95_P0": [round(float(np.percentile(c0_boot, 2.5)), 2), round(float(np.percentile(c0_boot, 97.5)), 2)],
                "dQ_per10mm_P1": round(float(ols.coef_[1] * 10.0), 2),
                "dQ_per10mm_P2": round(float(ols.coef_[2] * 10.0), 2),
            }

        # L15_re: Skenario kontrafaktual Mode B (BUKAN OPERASIONAL) pada Q awal P25/50/75/90 x hujan 0/5/10/20/50/100 mm + CI block bootstrap 14h
        sc15 = StandardScaler()
        X15_all = sc15.fit_transform(tr_s[f14].to_numpy())
        rg15 = Ridge(alpha=10.0).fit(X15_all, dq_h1)
        med_p1, med_p2, med_api = float(tr_s["P_lag_1"].median()), float(tr_s["P_lag_2"].median()), float(tr_s["API_085"].median())

        # Pre-fit 200 model block-bootstrap (blok 14 hari) untuk CI kontrafaktual
        n15 = len(tr_s)
        nb15 = int(np.ceil(n15 / 14))
        boot_models = []
        for _ in range(200):
            st = rng.integers(0, n15 - 14 + 1, size=nb15)
            ix = np.concatenate([np.arange(s, s + 14) for s in st])[:n15]
            boot_models.append(Ridge(alpha=10.0).fit(X15_all[ix], dq_h1[ix]))

        l15_tbl = {}
        for qp in (25, 50, 75, 90):
            qv = float(np.percentile(tr_s["debit_t"].to_numpy(), qp))
            l15_tbl[f"Q_P{qp} ({qv:.1f})"] = {}
            for p_mm in (0, 5, 10, 20, 50, 100):
                row_s = sc15.transform(np.array([[p_mm, med_p1, med_p2, med_api, qv]]))
                pt_dq = float(rg15.predict(row_s)[0])
                b_vals = [float(bm.predict(row_s)[0]) for bm in boot_models]
                l15_tbl[f"Q_P{qp} ({qv:.1f})"][f"{p_mm}mm"] = f"{pt_dq:+.1f} [{np.percentile(b_vals,2.5):+.1f}, {np.percentile(b_vals,97.5):+.1f}]"

        l14_l15_out[sh_lbl] = {"L14_re": l14_tbl, "L15_re_ModeB": l15_tbl}
        print(f"\n--- L14_re ({sh_lbl}) ---")
        print(json.dumps(l14_tbl, indent=2))
        print(f"\n--- L15_re Mode B BUKAN OPERASIONAL ({sh_lbl}) ---")
        print(json.dumps(l15_tbl, indent=2))

    # Hitung 4-fold CV (shift=+1 utama) untuk ringkasan EXP_L07_re..L39_re terpilih dan simpan JSON lengkap
    cv_l_re = {}
    df_f6_sh1, feats_f6_sh1 = bangun_fitur_f2_kausal(df_h, jendela=7, gpm_shift=1, pakai_hujan=True)
    fls_sh1 = buat_4fold_rolling_origin(df_f6_sh1, cfg)
    for tag_l, mdl_obj, is_s in [
        ("EXP_L07_re (Stepwise/OLS)", LinearRegression(), False),
        ("EXP_L08_re (RF)", RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1), False),
        ("EXP_L09_re (Ridge)", Ridge(alpha=10.0), True),
        ("EXP_L12_re (Terpisah Hujan/Kering)", None, True),
        ("EXP_L13_re (Terpisah Musim)", None, True),
        ("EXP_L19_re (LGBM Quantile 0.5)", MultiOutputRegressor(LGBMRegressor(objective="quantile", alpha=0.5, n_estimators=250, num_leaves=15, learning_rate=0.03, random_state=42, verbose=-1)), False),
    ]:
        sc_vals = []
        for _, ftr, fva in fls_sh1:
            Xtr, Xva = ftr[feats_f6_sh1].to_numpy(), fva[feats_f6_sh1].to_numpy()
            ytr, yva = ftr[tcols].to_numpy(), fva[tcols].to_numpy()
            if tag_l.startswith("EXP_L12"):
                mw = ftr["P_lag_0"].to_numpy() >= 1.0
                mwv = fva["P_lag_0"].to_numpy() >= 1.0
                s1, s2 = StandardScaler(), StandardScaler()
                m1 = Ridge(alpha=10.0).fit(s1.fit_transform(Xtr[mw]), ytr[mw])
                m2 = Ridge(alpha=10.0).fit(s2.fit_transform(Xtr[~mw]), ytr[~mw])
                pv = np.zeros_like(yva)
                if mwv.any(): pv[mwv] = np.maximum(m1.predict(s1.transform(Xva[mwv])), 0.0)
                if (~mwv).any(): pv[~mwv] = np.maximum(m2.predict(s2.transform(Xva[~mwv])), 0.0)
            elif tag_l.startswith("EXP_L13"):
                mw = pd.to_datetime(ftr["tanggal"]).dt.month.isin([11, 12, 1, 2, 3, 4]).to_numpy()
                mwv = pd.to_datetime(fva["tanggal"]).dt.month.isin([11, 12, 1, 2, 3, 4]).to_numpy()
                s1, s2 = StandardScaler(), StandardScaler()
                m1 = Ridge(alpha=10.0).fit(s1.fit_transform(Xtr[mw]), ytr[mw])
                m2 = Ridge(alpha=10.0).fit(s2.fit_transform(Xtr[~mw]), ytr[~mw])
                pv = np.zeros_like(yva)
                if mwv.any(): pv[mwv] = np.maximum(m1.predict(s1.transform(Xva[mwv])), 0.0)
                if (~mwv).any(): pv[~mwv] = np.maximum(m2.predict(s2.transform(Xva[~mwv])), 0.0)
            else:
                if is_s:
                    sc = StandardScaler()
                    Xtr, Xva = sc.fit_transform(Xtr), sc.transform(Xva)
                if "Quantile" in tag_l:
                    mdl_obj.fit(Xtr, np.log1p(ytr))
                    pv = np.maximum(np.expm1(mdl_obj.predict(Xva)), 0.0)
                else:
                    mdl_obj.fit(Xtr, ytr)
                    pv = np.maximum(mdl_obj.predict(Xva), 0.0)
            sc_vals.append(hitung_nse(yva[:, 0], pv[:, 0]))
        cv_l_re[tag_l] = f"{np.mean(sc_vals):.4f} +- {np.std(sc_vals):.4f}"
    print("\n--- Ringkasan 4-Fold CV (shift=+1 UTAMA) untuk Perwakilan Re-run L ---")
    print(json.dumps(cv_l_re, indent=2))

    summary_path = root_v2 / "results" / "blok1_ringkasan.json"
    summary_path.write_text(json.dumps({"blok1": hasil_b1, "l14_l15": l14_l15_out, "cv_l_re_sh1": cv_l_re}, indent=2), encoding="utf-8")
    print(f"\nRingkasan Blok 1 disimpan ke: {summary_path}")
    return hasil_b1
