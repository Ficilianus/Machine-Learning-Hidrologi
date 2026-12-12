"""
Langkah 2 & Langkah 3:
- Langkah 2: Uji kebocoran otomatis pada fitur hujan berbobot DAS Skenario A & B (termasuk varian c & j).
- Langkah 3: Ulangi baseline + Blok 1 pada Skenario A (utama, 18:00 WIB hari t) dan Skenario B
  (07:00 WIB hari t+1), memakai hujan berbobot DAS, target log-rasio, menjalankan varian b, c, j,
  melaporkan ΔNSE + CI 95% per horizon + koreksi perbandingan ganda (Holm-Bonferroni & BH-FDR).
Blok 2 tetap ditahan.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT_V2 = Path(__file__).resolve().parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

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
from src.leakage_audit import uji_kebocoran_kausal
from src.metrics import evaluasi_horizon, hitung_nse
from src.registry import _git_commit_short, perbarui_baris_registry

IMERG_DAS_CSV = Path(
    r"D:\7. Machine Learning Hidrologi\dataset\dataset debit n curah hujan\imerg_v07_halfhourly\imerg_v07_final_AB_2013_2022_das.csv"
)


def muat_data_dengan_hujan_das(
    cfg: Dict[str, Any],
    skenario: str,
    include_pda_2014: bool = False,
) -> pd.DataFrame:
    """
    Muat data harian kausal dengan mengganti hujan harian menjadi hujan berbobot poligon DAS
    dari IMERG V07 half-hourly (Skenario A: 18:00 WIB t-1..t; Skenario B: 07:00 WIB t..t+1).
    """
    assert skenario in ("A", "B")
    df_base = muat_data_harian_kausal(cfg, include_pda_2014=include_pda_2014)
    df_im = pd.read_csv(IMERG_DAS_CSV)
    df_im["tanggal"] = pd.to_datetime(df_im["tanggal"])

    pfx = f"gpm_{skenario}"
    cols_keep = [
        "tanggal",
        f"{pfx}_mm",
        f"{pfx}_max_cell_mm",
        f"{pfx}_frac_wet",
        f"{pfx}_hulu_mm",
        f"{pfx}_tengah_mm",
        f"{pfx}_hilir_mm",
        f"{pfx}_max_1h_mm",
        f"{pfx}_max_3h_mm",
        f"{pfx}_max_6h_mm",
        f"{pfx}_durasi_jam",
    ]
    df_im_sub = df_im[cols_keep].copy()
    df_im_sub.columns = [
        "tanggal", "hujan_das", "hujan_max_sel_das",
        "sp_frac_wet", "sp_hulu", "sp_tengah", "sp_hilir",
        "sp_max_1h", "sp_max_3h", "sp_max_6h", "sp_durasi_jam",
    ]

    df = pd.merge(df_base, df_im_sub, on="tanggal", how="left")
    maks_ff = int(cfg["preprocessing"]["maks_ffill_fitur_hari"])
    df["hujan"] = df["hujan_das"]
    df["hujan_max_sel"] = df["hujan_max_sel_das"]
    df["hujan_hilang"] = df["hujan"].isna().astype(int)
    df["hujan_ffill"] = df["hujan"].ffill(limit=maks_ff)
    df["hujan_max_sel_ffill"] = df["hujan_max_sel"].ffill(limit=maks_ff)
    for c in ["sp_frac_wet", "sp_hulu", "sp_tengah", "sp_hilir", "sp_max_1h", "sp_max_3h", "sp_max_6h", "sp_durasi_jam"]:
        df[c] = df[c].ffill(limit=maks_ff)
    return df.drop(columns=["hujan_das", "hujan_max_sel_das"])


def bangun_fitur_varian_das(
    df_h: pd.DataFrame,
    varian: str,
    jendela: int = 7,
) -> Tuple[pd.DataFrame, List[str], Optional[pd.Series]]:
    df_base, feats = bangun_fitur_f2_kausal(df_h, jendela=jendela, gpm_shift=0, pakai_hujan=True)
    df = df_base.copy()
    feats_out = list(feats)
    sample_weight_col = None

    p_eff = df_h["hujan_ffill"]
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
        # Fitur spasial & sub-harian berbasis poligon DAS (semua kausal pada hari t)
        "sp_frac_wet_0": df_h["sp_frac_wet"],
        "sp_hulu_0": df_h["sp_hulu"],
        "sp_tengah_0": df_h["sp_tengah"],
        "sp_hilir_0": df_h["sp_hilir"],
        "sp_hulu_1": df_h["sp_hulu"].shift(1),
        "sp_max_1h_0": df_h["sp_max_1h"],
        "sp_max_3h_0": df_h["sp_max_3h"],
        "sp_max_6h_0": df_h["sp_max_6h"],
        "sp_durasi_jam_0": df_h["sp_durasi_jam"],
        "sp_rasio_puncak3h": df_h["sp_max_3h"] / np.maximum(p_eff, 1.0),
    })
    df = pd.merge(df, df_aux, on="tanggal", how="left")

    if varian in ("a_baseline", "c_gpm_2014"):
        pass
    elif varian == "d_flag_lengkung":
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
    elif varian == "h_musim":
        tgl = pd.to_datetime(df["tanggal"])
        doy = tgl.dt.dayofyear.to_numpy(dtype=float)
        df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
        df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)
        df["ind_musim_hujan"] = tgl.dt.month.isin([11, 12, 1, 2, 3, 4]).astype(float)
        feats_out.extend(["sin_doy", "cos_doy", "ind_musim_hujan"])
    elif varian == "j_spasial":
        feats_out.extend([
            "sp_frac_wet_0", "sp_hulu_0", "sp_tengah_0", "sp_hilir_0", "sp_hulu_1",
            "sp_max_1h_0", "sp_max_3h_0", "sp_max_6h_0", "sp_durasi_jam_0", "sp_rasio_puncak3h",
        ])
    else:
        raise ValueError(f"Varian tidak dikenal: {varian}")

    wajib = feats_out + ["debit_t", "Q_t+1", "Q_t+2", "Q_t+3"]
    mask_ok = df[wajib].notna().all(axis=1)
    df_clean = df.loc[mask_ok].reset_index(drop=True)
    w_out = pd.Series(sample_weight_col[mask_ok.to_numpy()], index=df_clean.index) if sample_weight_col is not None else None
    return df_clean, feats_out, w_out


def _bootstrap_delta_dan_p(
    df_merged: pd.DataFrame,
    col_obs: str,
    col_a: str,
    col_b: str,
    block_hari: int = 14,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Block bootstrap 14 hari sejajar tanggal: mengembalikan dNSE, CI 95%, dan p-value dua sisi."""
    y = df_merged[col_obs].to_numpy()
    pa = df_merged[col_a].to_numpy()
    pb = df_merged[col_b].to_numpy()
    n = len(y)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_hari))
    deltas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, max(1, n - block_hari + 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block_hari, n)) for s in starts])[:n]
        deltas[b] = hitung_nse(y[idx], pa[idx]) - hitung_nse(y[idx], pb[idx])

    d_point = float(hitung_nse(y, pa) - hitung_nse(y, pb))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    # p-value bootstrap dua sisi (proporsi melintasi nol, minimum 1/(n_boot+1))
    p_le = (np.sum(deltas <= 0.0) + 1.0) / (n_boot + 1.0)
    p_ge = (np.sum(deltas >= 0.0) + 1.0) / (n_boot + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "dNSE": round(d_point, 4),
        "dNSE_boot_mean": round(float(np.mean(deltas)), 4),
        "CI95": [round(float(lo), 4), round(float(hi), 4)],
        "p_raw": round(p_two, 5),
        "nyata_raw": bool((lo > 0.0) or (hi < 0.0)),
    }


def _koreksi_ganda(p_values: List[float]) -> Tuple[List[float], List[float]]:
    """Kembalikan (p_holm, q_bh_fdr) untuk daftar p_values berukuran m."""
    m = len(p_values)
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    p_sorted = p[order]

    # Holm-Bonferroni
    holm_sorted = np.minimum(1.0, p_sorted * (m - np.arange(m)))
    holm_sorted = np.maximum.accumulate(holm_sorted)
    p_holm = np.empty(m, dtype=float)
    p_holm[order] = holm_sorted

    # Benjamini-Hochberg FDR
    bh_sorted = np.minimum(1.0, p_sorted * m / (np.arange(m) + 1.0))
    bh_sorted = np.minimum.accumulate(bh_sorted[::-1])[::-1]
    q_bh = np.empty(m, dtype=float)
    q_bh[order] = bh_sorted

    return [round(float(x), 5) for x in p_holm], [round(float(x), 5) for x in q_bh]


def jalankan_langkah2_uji_kebocoran(cfg: Dict[str, Any]) -> Dict[str, Any]:
    print("=== LANGKAH 2: UJI KEBOCORAN OTOMATIS FITUR HUJAN BERBOBOT DAS (SKENARIO A & B) ===", flush=True)
    cut_dates = ["2018-06-15", "2020-06-15", "2022-06-15"]
    res_all: Dict[str, Any] = {}
    for sk in ("A", "B"):
        df_h = muat_data_dengan_hujan_das(cfg, skenario=sk, include_pda_2014=True)
        res_sk: Dict[str, Any] = {}
        for cd in cut_dates:
            lulus_f, md_f, _ = uji_kebocoran_kausal(
                df_h,
                lambda d: bangun_fitur_varian_das(d, "j_spasial", jendela=7)[:2],
                tanggal_uji=cd,
            )
            res_sk[cd] = {"max_diff_fitur_spasial": md_f, "LULUS": lulus_f}
            print(f"  Skenario {sk} | t_cut={cd} | fitur j_spasial + 2014: max_diff={md_f:.1e} -> {'LULUS' if lulus_f else 'GAGAL'}", flush=True)
            if not lulus_f:
                raise RuntimeError(f"KEBOCORAN TERDETEKSI pada Skenario {sk} t_cut={cd}!")
        res_all[f"Skenario_{sk}"] = res_sk
    return res_all


def _jalankan_cv_lograsio(
    df_f: pd.DataFrame,
    feats: List[str],
    w_ser: Optional[pd.Series],
    model_name: str,
    varian: str,
    cfg: Dict[str, Any],
    root_v2: Path,
    tag_id: str,
) -> Tuple[pd.DataFrame, Dict[int, List[float]], np.ndarray, List[Dict[str, float]]]:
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
            lgb = MultiOutputRegressor(LGBMRegressor(
                n_estimators=250, num_leaves=15, learning_rate=0.04, subsample=0.8, random_state=42, verbose=-1
            ))
            if w_tr is not None:
                lgb.fit(X_tr_raw, y_tr_lr, sample_weight=w_tr)
            else:
                lgb.fit(X_tr_raw, y_tr_lr)
            p_lr = lgb.predict(X_te_raw)
        elif model_name == "LSTM":
            cut = int(len(X_tr_s) * 0.85)
            Xtr3 = X_tr_s[:cut][:, None, :]
            Xva3 = X_tr_s[cut:][:, None, :]
            Xte3 = X_te_s[:, None, :]
            m = _latih_nn_dengan_history(
                _SeqModel("lstm", X_tr_s.shape[1], hidden=32, out_dim=3, dropout=0.2),
                Xtr3, y_tr_lr[:cut], Xva3, y_tr_lr[cut:],
                root_v2 / "results" / "history" / f"{tag_id}_f{fold_tag}_s42.csv",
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


def jalankan_langkah3_blok1_das(cfg: Dict[str, Any], root_v2: Path) -> Dict[str, Any]:
    print("\n=== LANGKAH 3: BASELINE + BLOK 1 HUJAN BERBOBOT DAS (SKENARIO A UTAMA & B, TARGET LOG-RASIO) ===", flush=True)
    git_c = _git_commit_short(root_v2.parent)

    varian_specs = [
        ("a_baseline", ["EXP_part13", "EXP_part14", "EXP_part15"]),
        ("c_gpm_2014", ["EXP_part19", "EXP_part20", "EXP_part21"]),
        ("d_flag_lengkung", ["EXP_part22", "EXP_part23", "EXP_part24"]),
        ("e_tma_lag", ["EXP_part25", "EXP_part26", "EXP_part27"]),
        ("f_log1p_robust", ["EXP_part28", "EXP_part29", "EXP_part30"]),
        ("g_antecedent_lengkap", ["EXP_part31", "EXP_part32", "EXP_part33"]),
        ("h_musim", ["EXP_part34", "EXP_part35", "EXP_part36"]),
        ("j_spasial", ["EXP_part40", "EXP_part41", "EXP_part42"]),
    ]
    models = ["Ridge", "LightGBM", "LSTM"]

    # Muat data harian sekali per (skenario, include_2014)
    data_cache = {
        ("A", False): muat_data_dengan_hujan_das(cfg, "A", include_pda_2014=False),
        ("A", True): muat_data_dengan_hujan_das(cfg, "A", include_pda_2014=True),
        ("B", False): muat_data_dengan_hujan_das(cfg, "B", include_pda_2014=False),
        ("B", True): muat_data_dengan_hujan_das(cfg, "B", include_pda_2014=True),
    }
    h_data_A = hash_dataframe(data_cache[("A", False)])

    oof_store: Dict[Tuple[str, str, str], pd.DataFrame] = {}
    hasil_sk: Dict[str, Dict[str, Any]] = {"Skenario_A": {}, "Skenario_B": {}}
    # Simpan semua perbandingan (skenario, varian, model, horizon) untuk koreksi perbandingan ganda
    comp_records: List[Dict[str, Any]] = []

    for varian, exp_ids in varian_specs:
        inc_2014 = (varian == "c_gpm_2014")
        for mdl_name, eid in zip(models, exp_ids):
            t0 = time.time()
            per_sk = {}
            for sk in ("A", "B"):
                df_h = data_cache[(sk, inc_2014)]
                df_f, feats, w_ser = bangun_fitur_varian_das(df_h, varian, jendela=7)
                df_oof, fold_nses, p_te, m_uji = _jalankan_cv_lograsio(
                    df_f, feats, w_ser, mdl_name, varian, cfg, root_v2, f"{eid}_das_{sk}"
                )
                oof_store[(sk, mdl_name, varian)] = df_oof

                deltas = {}
                if varian != "a_baseline":
                    base_oof = oof_store[(sk, mdl_name, "a_baseline")]
                    for h in (1, 2, 3):
                        m_df = pd.merge(
                            df_oof[["tanggal", f"obs_h{h}", f"pred_h{h}"]],
                            base_oof[["tanggal", f"pred_h{h}"]],
                            on="tanggal", suffixes=("", "_base"),
                        )
                        bt = _bootstrap_delta_dan_p(m_df, f"obs_h{h}", f"pred_h{h}", f"pred_h{h}_base", block_hari=14, n_boot=1000, seed=42)
                        deltas[f"h{h}"] = bt
                        comp_records.append({
                            "skenario": sk, "varian": varian, "model": mdl_name, "horizon": f"h{h}", "ref": bt
                        })

                per_sk[sk] = {
                    "cv_h1": f"{np.mean(fold_nses[1]):.4f} +- {np.std(fold_nses[1]):.4f}",
                    "cv_h2": f"{np.mean(fold_nses[2]):.4f} +- {np.std(fold_nses[2]):.4f}",
                    "cv_h3": f"{np.mean(fold_nses[3]):.4f} +- {np.std(fold_nses[3]):.4f}",
                    "uji_lama_h1": round(m_uji[0]["NSE"], 4),
                    "n_tot": len(df_f),
                    "n_fitur": len(feats),
                    "deltas_vs_base": deltas,
                    "p_te": p_te,
                    "m_uji": m_uji,
                }
                hasil_sk[f"Skenario_{sk}"][f"{eid}_{mdl_name}_{varian}"] = {
                    k: v for k, v in per_sk[sk].items() if k not in {"p_te", "m_uji"}
                }

            rA, rB = per_sk["A"], per_sk["B"]
            perbarui_baris_registry(root_v2, eid, {
                "status": "SELESAI",
                "target": "log_rasio",
                "waktu_terbit_prediksi": "18:00 WIB hari t (Skenario A utama); pembanding 07:00 WIB t+1 (Skenario B)",
                "hyperparameter_terbaik": json.dumps({
                    "varian": varian, "hujan": "IMERG_V07_berbobot_DAS_SRTM30m", "target": "log_rasio",
                    "Skenario_A_18WIB": {"cv_h1": rA["cv_h1"], "cv_h2": rA["cv_h2"], "cv_h3": rA["cv_h3"], "deltas": rA["deltas_vs_base"]},
                    "Skenario_B_07WIB": {"cv_h1": rB["cv_h1"], "cv_h2": rB["cv_h2"], "cv_h3": rB["cv_h3"], "deltas": rB["deltas_vs_base"]},
                }, ensure_ascii=False),
                "cv_NSE_h1_mean_std": rA["cv_h1"],
                "cv_NSE_h2_mean_std": rA["cv_h2"],
                "cv_NSE_h3_mean_std": rA["cv_h3"],
                "uji_lama_NSE_h1": f"{rA['m_uji'][0]['NSE']:.4f}",
                "uji_lama_NSE_h2": f"{rA['m_uji'][1]['NSE']:.4f}",
                "uji_lama_NSE_h3": f"{rA['m_uji'][2]['NSE']:.4f}",
                "uji_lama_KGE_h1": f"{rA['m_uji'][0]['KGE']:.4f}",
                "uji_lama_RMSE_h1": f"{rA['m_uji'][0]['RMSE']:.2f}",
                "uji_lama_PBIAS_h1": f"{rA['m_uji'][0]['PBIAS']:.2f}",
                "uji_lama_PI_h1": f"{rA['m_uji'][0]['PI']:.4f}",
                "durasi_detik": round(time.time() - t0, 2),
                "hash_data": h_data_A,
                "hash_prediksi": hash_array(rA["p_te"]),
                "git_commit": git_c,
                "catatan": f"Blok 1 DAS ({varian}, log-rasio) | Skenario A (18:00 WIB) CV h1={rA['cv_h1']} | Skenario B (07:00 WIB) CV h1={rB['cv_h1']}",
            })
            print(f"[{eid}] {mdl_name:<8} | {varian:<20} | A(18WIB) h1={rA['cv_h1']} | B(07WIB) h1={rB['cv_h1']}", flush=True)

    # Varian b (EXP_part16..18): perbandingan langsung batas hari Skenario A (18:00 WIB) vs Skenario B (07:00 WIB) pada baseline
    varian_b_out: Dict[str, Any] = {}
    for mdl_name, eid_b in zip(models, ["EXP_part16", "EXP_part17", "EXP_part18"]):
        oof_A = oof_store[("A", mdl_name, "a_baseline")]
        oof_B = oof_store[("B", mdl_name, "a_baseline")]
        d_ab = {}
        for h in (1, 2, 3):
            m_df = pd.merge(
                oof_A[["tanggal", f"obs_h{h}", f"pred_h{h}"]],
                oof_B[["tanggal", f"pred_h{h}"]],
                on="tanggal", suffixes=("", "_B"),
            )
            d_ab[f"h{h}"] = _bootstrap_delta_dan_p(m_df, f"obs_h{h}", f"pred_h{h}", f"pred_h{h}_B", block_hari=14, n_boot=1000, seed=42)
        varian_b_out[mdl_name] = d_ab
        perbarui_baris_registry(root_v2, eid_b, {
            "status": "SELESAI",
            "target": "log_rasio",
            "waktu_terbit_prediksi": "Perbandingan Skenario A (18:00 WIB t) vs Skenario B (07:00 WIB t+1)",
            "hyperparameter_terbaik": json.dumps({"varian": "b_batas_hari", "A_minus_B": d_ab}, ensure_ascii=False),
            "cv_NSE_h1_mean_std": hasil_sk["Skenario_A"][f"EXP_part{13+models.index(mdl_name)}_{mdl_name}_a_baseline"]["cv_h1"],
            "cv_NSE_h2_mean_std": hasil_sk["Skenario_A"][f"EXP_part{13+models.index(mdl_name)}_{mdl_name}_a_baseline"]["cv_h2"],
            "cv_NSE_h3_mean_std": hasil_sk["Skenario_A"][f"EXP_part{13+models.index(mdl_name)}_{mdl_name}_a_baseline"]["cv_h3"],
            "hash_data": h_data_A,
            "git_commit": git_c,
            "catatan": f"Varian b (batas hari DAS): A(18WIB) - B(07WIB) h1={d_ab['h1']['dNSE']:+.4f} CI{d_ab['h1']['CI95']}",
        })
        print(f"[{eid_b}] Varian b ({mdl_name:<8}) A(18WIB) - B(07WIB): h1={d_ab['h1']['dNSE']:+.4f} CI{d_ab['h1']['CI95']} | h2={d_ab['h2']['dNSE']:+.4f} | h3={d_ab['h3']['dNSE']:+.4f}", flush=True)

    # Koreksi perbandingan ganda per skenario (m = 7 varian x 3 model x 3 horizon = 63) & gabungan (m = 126)
    mt_summary: Dict[str, Any] = {}
    for sk in ("A", "B"):
        recs_sk = [r for r in comp_records if r["skenario"] == sk]
        p_raws = [r["ref"]["p_raw"] for r in recs_sk]
        p_holm, q_fdr = _koreksi_ganda(p_raws)
        n_raw = 0
        n_holm = 0
        n_fdr = 0
        lolos_holm_list = []
        lolos_fdr_list = []
        for r, ph, qf in zip(recs_sk, p_holm, q_fdr):
            r["ref"]["p_holm_per_sk"] = ph
            r["ref"]["q_fdr_per_sk"] = qf
            if r["ref"]["nyata_raw"]:
                n_raw += 1
            if ph < 0.05:
                n_holm += 1
                lolos_holm_list.append(f"{r['varian']}|{r['model']}|{r['horizon']} (dNSE={r['ref']['dNSE']:+.4f}, p_holm={ph:.4f})")
            if qf < 0.05:
                n_fdr += 1
                lolos_fdr_list.append(f"{r['varian']}|{r['model']}|{r['horizon']} (dNSE={r['ref']['dNSE']:+.4f}, q_fdr={qf:.4f})")
        mt_summary[f"Skenario_{sk}"] = {
            "m_perbandingan": len(recs_sk),
            "nyata_raw_p005": n_raw,
            "nyata_holm_p005": n_holm,
            "nyata_fdr_q005": n_fdr,
            "daftar_lolos_holm": lolos_holm_list,
            "daftar_lolos_fdr": lolos_fdr_list,
        }

    # Koreksi gabungan A+B (m = 126)
    p_all = [r["ref"]["p_raw"] for r in comp_records]
    ph_all, qf_all = _koreksi_ganda(p_all)
    mt_summary["Gabungan_A_dan_B"] = {
        "m_perbandingan_total": len(comp_records),
        "nyata_raw_p005": sum(1 for r in comp_records if r["ref"]["nyata_raw"]),
        "nyata_holm_p005": sum(1 for x in ph_all if x < 0.05),
        "nyata_fdr_q005": sum(1 for x in qf_all if x < 0.05),
    }

    return {
        "target": "log_rasio = log(Q_{t+h} / Q_t), dikembalikan ke m3/s via Q_t * exp(pred)",
        "varian_b_A_minus_B": varian_b_out,
        "koreksi_perbandingan_ganda": mt_summary,
        "hasil_blok1": hasil_sk,
    }


def main() -> None:
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    res_l2 = jalankan_langkah2_uji_kebocoran(cfg)
    res_l3 = jalankan_langkah3_blok1_das(cfg, ROOT_V2)

    out_path = ROOT_V2 / "results" / "langkah2_3_blok1_das.json"
    out_path.write_text(json.dumps({"langkah2_kebocoran": res_l2, "langkah3_blok1_das": res_l3}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== SELESAI LANGKAH 2 & 3 -> {out_path} ===", flush=True)
    print("Koreksi perbandingan ganda:", json.dumps(res_l3["koreksi_perbandingan_ganda"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
