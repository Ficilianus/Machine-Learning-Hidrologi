"""
Eksekutor Blok 7 — 6 Analisis Hujan-Debit Berbasis Hujan Berbobot Poligon DAS (EXP_part275..280)
================================================================================================
Memakai data Skenario A (utama, 18:00 WIB hari t) & Skenario B (pembanding, 07:00 WIB hari t+1).
Menghasilkan analisis kuantitatif untuk:
- EXP_part275: Hari biasa/resesi (<1 mm) per musim + konstanta resesi k = Q(t+1)/Q(t)
- EXP_part276: Hari hujan per kelas (1-5, 5-20, 20-50, >50 mm) x kelas Q awal + n & CI 95%
- EXP_part277: Korelasi lag 0..15 hari per musim (Pearson, Spearman, parsial mengontrol Q(t))
- EXP_part278: Analisis kejadian banjir (Q >= P90, jeda >= 5 hari): jumlah, puncak, volume, rasio limpasan
- EXP_part279: Interpretabilitas (Permutation importance & SHAP pada CatBoost FS2 Skenario A)
- EXP_part280: Skenario hujan X mm saat debit Y (Mode B — asosiasi model, BUKAN operasional) + n sel & EKSTRAPOLASI
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shap
import yaml
from catboost import CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression

ROOT_V2 = Path(__file__).resolve().parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok2_kompetisi import bangun_fitur_fs
from src.data_pipeline import ambil_uji_lama
from src.langkah2_3_blok1_das import muat_data_dengan_hujan_das
from src.registry import _git_commit_short, perbarui_baris_registry


def _partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if np.sum(m) < 20:
        return float("nan")
    xm, ym, zm = x[m], y[m], z[m].reshape(-1, 1)
    rx = xm - LinearRegression().fit(zm, xm).predict(zm)
    ry = ym - LinearRegression().fit(zm, ym).predict(zm)
    return float(np.corrcoef(rx, ry)[0, 1])


def jalankan_blok7() -> None:
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    git_c = _git_commit_short(ROOT_V2.parent)
    out: Dict[str, Any] = {}

    print("=== BLOK 7: 6 ANALISIS HUJAN-DEBIT BERBASIS POLIGON DAS ===", flush=True)
    dfA = muat_data_dengan_hujan_das(cfg, "A", include_pda_2014=False)
    dfB = muat_data_dengan_hujan_das(cfg, "B", include_pda_2014=False)

    for df in (dfA, dfB):
        df["Q_next"] = df["debit_target"].shift(-1)
        df["dQ"] = df["Q_next"] - df["debit_target"]
        df["k_resesi"] = df["Q_next"] / np.maximum(df["debit_target"], 1e-6)
        df["musim"] = np.where(pd.to_datetime(df["tanggal"]).dt.month.isin([11, 12, 1, 2, 3, 4]), "Hujan (Nov-Apr)", "Kemarau (Mei-Okt)")

    # --- EXP_part275: Hari biasa / resesi (< 1 mm) ---
    res_275: Dict[str, Any] = {}
    for sk, df in [("A", dfA), ("B", dfB)]:
        sub = df[(df["hujan"] < 1.0) & df["debit_target"].notna() & df["Q_next"].notna()]
        sk_d = {}
        for ms, g in sub.groupby("musim"):
            sk_d[ms] = {
                "n": int(len(g)),
                "Q_median": round(float(g["debit_target"].median()), 2),
                "Q_P25_P75": [round(float(g["debit_target"].quantile(0.25)), 2), round(float(g["debit_target"].quantile(0.75)), 2)],
                "dQ_median": round(float(g["dQ"].median()), 2),
                "dQ_P25_P75": [round(float(g["dQ"].quantile(0.25)), 2), round(float(g["dQ"].quantile(0.75)), 2)],
                "k_resesi_median": round(float(g["k_resesi"].median()), 4),
            }
        res_275[f"Skenario_{sk}"] = sk_d
    out["EXP_part275_hari_biasa_resesi"] = res_275
    print("  [EXP_part275] Resesi (<1 mm) selesai:", res_275["Skenario_A"], flush=True)

    # --- EXP_part276: Hari hujan per kelas x kelas Q awal + CI 95% ---
    res_276: Dict[str, Any] = {}
    rng = np.random.default_rng(42)
    p_bins = [("1-5mm", 1.0, 5.0), ("5-20mm", 5.0, 20.0), ("20-50mm", 20.0, 50.0), (">50mm", 50.0, 1e9)]
    for sk, df in [("A", dfA), ("B", dfB)]:
        v = df.dropna(subset=["hujan", "debit_target", "dQ"]).copy()
        q33, q67 = np.percentile(v["debit_target"], [33.3, 66.7])
        q_cls = [
            (f"Rendah (<={q33:.1f})", v["debit_target"] <= q33),
            (f"Sedang ({q33:.1f}-{q67:.1f})", (v["debit_target"] > q33) & (v["debit_target"] <= q67)),
            (f"Tinggi (>{q67:.1f})", v["debit_target"] > q67),
        ]
        tbl = {}
        for qlbl, qm in q_cls:
            tbl[qlbl] = {}
            for plbl, plo, phi in p_bins:
                g = v[qm & (v["hujan"] >= plo) & (v["hujan"] < phi)]["dQ"].to_numpy()
                n_g = len(g)
                if n_g >= 5:
                    boots = [float(np.mean(rng.choice(g, size=n_g, replace=True))) for _ in range(500)]
                    lo, hi = np.percentile(boots, [2.5, 97.5])
                    tag = " [jarang]" if n_g < 15 else ""
                    tbl[qlbl][plbl] = f"{np.mean(g):+.1f} [{lo:+.1f}, {hi:+.1f}] (n={n_g}){tag}"
                else:
                    tbl[qlbl][plbl] = f"{np.mean(g):+.1f} (n={n_g}) [EKSTRAP]" if n_g > 0 else "n=0 [EKSTRAP]"
        res_276[f"Skenario_{sk}"] = tbl
    out["EXP_part276_hari_hujan_kelas"] = res_276
    print("  [EXP_part276] Kelas hujan x Q awal selesai.", flush=True)

    # --- EXP_part277: Korelasi lag 0..15 per musim (Pearson, Spearman, parsial) ---
    res_277: Dict[str, Any] = {}
    for sk, df in [("A", dfA), ("B", dfB)]:
        sk_l = {}
        for ms in ("Hujan (Nov-Apr)", "Kemarau (Mei-Okt)"):
            g = df[df["musim"] == ms].copy()
            lags_out = {}
            for lag in (0, 1, 2, 3, 5, 7, 10, 15):
                px = g["hujan"].shift(lag).to_numpy()
                qy = g["Q_next"].to_numpy()
                qt = g["debit_target"].to_numpy()
                m = np.isfinite(px) & np.isfinite(qy) & np.isfinite(qt)
                r_p = float(np.corrcoef(px[m], qy[m])[0, 1])
                r_s = float(spearmanr(px[m], qy[m]).statistic)
                r_part = _partial_corr(px, qy, qt)
                lags_out[f"lag_{lag}"] = {"pearson": round(r_p, 4), "spearman": round(r_s, 4), "parsial_ctrl_Qt": round(r_part, 4)}
            sk_l[ms] = lags_out
        res_277[f"Skenario_{sk}"] = sk_l
    out["EXP_part277_korelasi_lag_musim"] = res_277
    print("  [EXP_part277] Korelasi lag 0..15 per musim selesai.", flush=True)

    # --- EXP_part278: Analisis kejadian banjir (Q >= P90, jeda >= 5 hari) ---
    vA = dfA.dropna(subset=["debit_target", "hujan"]).reset_index(drop=True)
    p90 = float(np.percentile(vA["debit_target"], 90))
    idx_hi = np.where(vA["debit_target"].to_numpy() >= p90)[0]
    events = []
    if len(idx_hi) > 0:
        cur = [idx_hi[0]]
        for ix in idx_hi[1:]:
            if ix - cur[-1] <= 5:
                cur.append(ix)
            else:
                events.append(cur)
                cur = [ix]
        events.append(cur)
    ev_stats = []
    luas_das_m2 = 1746.1 * 1e6
    for ev in events:
        i0, i1 = max(0, ev[0] - 2), min(len(vA) - 1, ev[-1] + 2)
        seg = vA.iloc[i0:i1 + 1]
        q_pk = float(seg["debit_target"].max())
        t_pk = str(seg.loc[seg["debit_target"].idxmax(), "tanggal"].date())
        vol_m3 = float(seg["debit_target"].sum() * 86400.0)
        p_tot_mm = float(seg["hujan"].sum())
        vol_p_m3 = max(p_tot_mm * 1e-3 * luas_das_m2, 1.0)
        rc = vol_m3 / vol_p_m3
        ev_stats.append({"t_puncak": t_pk, "durasi_hari": len(ev), "Q_puncak_m3s": round(q_pk, 1), "P_event_mm": round(p_tot_mm, 1), "rasio_vol_Q_per_P": round(rc, 3)})
    res_278 = {
        "ambang_P90_m3s": round(p90, 2),
        "jumlah_kejadian_banjir_independen": len(ev_stats),
        "median_durasi_hari": round(float(np.median([e["durasi_hari"] for e in ev_stats])), 1) if ev_stats else 0,
        "median_Q_puncak_m3s": round(float(np.median([e["Q_puncak_m3s"] for e in ev_stats])), 1) if ev_stats else 0,
        "median_rasio_vol_Q_per_P": round(float(np.median([e["rasio_vol_Q_per_P"] for e in ev_stats])), 3) if ev_stats else 0,
        "top_5_banjir": sorted(ev_stats, key=lambda x: x["Q_puncak_m3s"], reverse=True)[:5],
    }
    out["EXP_part278_analisis_banjir"] = res_278
    print(f"  [EXP_part278] Kejadian banjir independen: {len(ev_stats)} (P90={p90:.1f} m3/s).", flush=True)

    # --- EXP_part279: Interpretabilitas (Permutation Importance & SHAP pada CatBoost FS2 Skenario A) ---
    df_fs2, feats_fs2 = bangun_fitur_fs(dfA, "FS2", jendela=7)
    tr2, te2 = ambil_uji_lama(df_fs2, cfg)
    cut = int(len(tr2) * 0.80)
    tr_i, va_i = tr2.iloc[:cut], tr2.iloc[cut:]
    y_tr_l = np.log1p(np.maximum(tr_i["Q_t+1"].to_numpy(), 0.0))
    y_va_l = np.log1p(np.maximum(va_i["Q_t+1"].to_numpy(), 0.0))
    cb = CatBoostRegressor(iterations=300, depth=5, learning_rate=0.04, random_seed=42, verbose=0, allow_writing_files=False)
    cb.fit(tr_i[feats_fs2].to_numpy(), y_tr_l)

    pi = permutation_importance(cb, va_i[feats_fs2].to_numpy(), y_va_l, n_repeats=10, random_state=42, n_jobs=-1)
    top_pi = sorted(zip(feats_fs2, pi.importances_mean), key=lambda x: x[1], reverse=True)[:12]

    explainer = shap.TreeExplainer(cb)
    sv = explainer.shap_values(va_i[feats_fs2].to_numpy())
    mean_abs_shap = np.mean(np.abs(sv), axis=0)
    top_shap = sorted(zip(feats_fs2, mean_abs_shap), key=lambda x: x[1], reverse=True)[:12]

    out["EXP_part279_interpretabilitas"] = {
        "model": "CatBoost_FS2_log_Q (Skenario A, val internal)",
        "top_12_permutation_importance": [(k, round(float(v), 5)) for k, v in top_pi],
        "top_12_shap_mean_abs": [(k, round(float(v), 5)) for k, v in top_shap],
    }
    print("  [EXP_part279] Top-5 SHAP:", out["EXP_part279_interpretabilitas"]["top_12_shap_mean_abs"][:5], flush=True)

    # --- EXP_part280: Skenario hujan X mm saat debit Y (Mode B — asosiasi model, BUKAN operasional) ---
    p_grid = [0.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    p_bins_c = [("0mm", -0.1, 0.5), ("5mm", 2.5, 7.5), ("10mm", 7.5, 15.0), ("20mm", 15.0, 35.0), ("50mm", 35.0, 75.0), ("100mm", 75.0, 1e9)]
    res_280 = {}
    for sk, df_raw in [("A", dfA), ("B", dfB)]:
        df_s, feats_s = bangun_fitur_fs(df_raw, "FS2", jendela=7)
        tr_s, _ = ambil_uji_lama(df_s, cfg)
        f5 = ["P_lag_0", "P_lag_1", "P_lag_2", "API_085", "Q_lag_0"]
        X5 = tr_s[f5].to_numpy()
        dq5 = tr_s["Q_t+1"].to_numpy() - tr_s["debit_t"].to_numpy()
        q_arr, p_arr = tr_s["debit_t"].to_numpy(), tr_s["P_lag_0"].to_numpy()
        med_api = float(np.median(tr_s["API_085"].to_numpy()))
        qp = [float(np.percentile(q_arr, p)) for p in (25, 50, 75, 90)]
        q_lvls = [(f"Q_P25 ({qp[0]:.1f})", qp[0]), (f"Q_P50 ({qp[1]:.1f})", qp[1]), (f"Q_P75 ({qp[2]:.1f})", qp[2]), (f"Q_P90 ({qp[3]:.1f})", qp[3])]
        mids = [0.5 * (qp[0] + qp[1]), 0.5 * (qp[1] + qp[2]), 0.5 * (qp[2] + qp[3])]
        q_edges = [(-1e9, mids[0]), (mids[0], mids[1]), (mids[1], mids[2]), (mids[2], 1e9)]

        cb5 = CatBoostRegressor(iterations=250, depth=4, learning_rate=0.04, random_seed=42, verbose=0, allow_writing_files=False).fit(X5, dq5)
        tbl = {}
        for (qlbl, q0), (qlo, qhi) in zip(q_lvls, q_edges):
            tbl[qlbl] = {}
            mq = (q_arr > qlo) & (q_arr <= qhi)
            for p0, (plbl, plo, phi) in zip(p_grid, p_bins_c):
                n_c = int(np.sum(mq & (p_arr > plo) & (p_arr <= phi)))
                pred_dq = float(cb5.predict(np.array([[p0, 0.0, 0.0, med_api, q0]]))[0])
                tag = " [EKSTRAP]" if n_c < 5 else (" [jarang]" if n_c < 15 else "")
                tbl[qlbl][plbl] = f"{pred_dq:+.1f} (n={n_c}){tag}"
        res_280[f"Skenario_{sk}"] = tbl
    out["EXP_part280_skenario_hujan_x_ModeB"] = res_280
    print("  [EXP_part280] Skenario kontrafaktual Mode B (CatBoost DAS) selesai.", flush=True)

    # Perbarui registry.csv untuk EXP_part275..280
    for eid, cat in [
        ("EXP_part275", "Blok 7 resesi (<1mm) DAS A & B selesai"),
        ("EXP_part276", "Blok 7 kelas hujan x Q awal + CI 95% selesai"),
        ("EXP_part277", "Blok 7 korelasi lag 0..15 per musim (Pearson/Spearman/parsial) selesai"),
        ("EXP_part278", f"Blok 7 analisis banjir independen (n={len(ev_stats)}, P90={p90:.1f}) selesai"),
        ("EXP_part279", "Blok 7 interpretabilitas Permutation & SHAP (CatBoost FS2 A) selesai"),
        ("EXP_part280", "Blok 7 skenario kontrafaktual Mode B (BUKAN operasional) + n sel selesai"),
    ]:
        perbarui_baris_registry(ROOT_V2, eid, {
            "status": "SELESAI",
            "waktu_terbit_prediksi": "18:00 WIB hari t (Skenario A utama) & 07:00 WIB t+1 (Skenario B)",
            "git_commit": git_c,
            "catatan": cat,
        })

    out_path = ROOT_V2 / "results" / "blok7_ringkasan.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== BLOK 7 SELESAI -> {out_path} ===", flush=True)


if __name__ == "__main__":
    jalankan_blok7()
