"""
Eksekutor Blok 1b — Audit Selisih Ridge (Blok 0b vs Blok 1), L15 Interaksi & Nonlinear
dengan Jumlah Kejadian per Sel & Tanda Ekstrapolasi, serta Pembersihan Klaim.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT_V2 = Path(__file__).resolve().parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok1_ablasi import _bangun_fitur_varian
from src.data_pipeline import (
    ambil_uji_lama,
    bangun_fitur_f2_kausal,
    buat_4fold_rolling_origin,
    muat_data_harian_kausal,
)
from src.metrics import hitung_nse


def _block_boot_indices(n: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, max(1, n - block_len + 1), size=n_blocks)
    idx = np.concatenate([np.arange(s, min(s + block_len, n)) for s in starts])[:n]
    return idx


def audit_selisih_ridge(cfg: Dict[str, Any], df_h: pd.DataFrame) -> Dict[str, Any]:
    """Butir 1: Bandingkan sampel, fitur, alpha, dan transformasi target Blok 0b vs Blok 1."""
    tcols = ["Q_t+1", "Q_t+2", "Q_t+3"]
    hasil: Dict[str, Any] = {}

    for sh in (0, 1):
        df_0b, feats_0b = bangun_fitur_f2_kausal(df_h, jendela=7, gpm_shift=sh, pakai_hujan=True)
        df_b1, feats_b1, _ = _bangun_fitur_varian(df_h, "a_baseline", gpm_shift=sh, jendela=7)

        fls_0b = buat_4fold_rolling_origin(df_0b, cfg)
        fls_b1 = buat_4fold_rolling_origin(df_b1, cfg)

        fold_sizes_0b = [(fid, len(ftr), len(fva)) for fid, ftr, fva in fls_0b]
        fold_sizes_b1 = [(fid, len(ftr), len(fva)) for fid, ftr, fva in fls_b1]

        def _eval_ridge(fls, feats, target_mode: str, alpha: float) -> Dict[str, str]:
            nses = {1: [], 2: [], 3: []}
            for _, ftr, fva in fls:
                sc = StandardScaler()
                Xtr = sc.fit_transform(ftr[feats].to_numpy())
                Xva = sc.transform(fva[feats].to_numpy())
                qtr = ftr["debit_t"].to_numpy()
                qva = fva["debit_t"].to_numpy()
                if target_mode == "level":
                    ytr = ftr[tcols].to_numpy()
                    rg = Ridge(alpha=alpha, random_state=42).fit(Xtr, ytr)
                    pv = np.maximum(rg.predict(Xva), 0.0)
                else:
                    ytr = np.log(np.maximum(ftr[tcols].to_numpy(), 1e-6) / np.maximum(qtr.reshape(-1, 1), 1e-6))
                    rg = Ridge(alpha=alpha, random_state=42).fit(Xtr, ytr)
                    plr = rg.predict(Xva)
                    pv = np.maximum(qva.reshape(-1, 1) * np.exp(np.clip(plr, -5.0, 5.0)), 0.0)
                for j, h in enumerate((1, 2, 3)):
                    nses[h].append(hitung_nse(fva[tcols[j]].to_numpy(), pv[:, j]))
            return {f"h{h}": f"{np.mean(nses[h]):.4f} +- {np.std(nses[h]):.4f}" for h in (1, 2, 3)}

        alpha_grid = {}
        for a in (1.0, 10.0, 50.0, 100.0):
            alpha_grid[f"alpha_{a}"] = {
                "target_level": _eval_ridge(fls_0b, feats_0b, "level", a)["h1"],
                "target_log_rasio": _eval_ridge(fls_b1, feats_b1, "log_rasio", a)["h1"],
            }

        hasil[f"shift_{sh:+d}"] = {
            "n_tot_blok0b": len(df_0b),
            "n_tot_blok1": len(df_b1),
            "tanggal_sama_persis": bool((df_0b["tanggal"].values == df_b1["tanggal"].values).all()) if len(df_0b) == len(df_b1) else False,
            "n_fitur_blok0b": len(feats_0b),
            "n_fitur_blok1": len(feats_b1),
            "fitur_sama_persis": feats_0b == feats_b1,
            "daftar_fitur": feats_0b,
            "fold_sizes_blok0b": fold_sizes_0b,
            "fold_sizes_blok1": fold_sizes_b1,
            "alpha_blok0b": 10.0,
            "alpha_blok1": 10.0,
            "blok0b_level_a10": _eval_ridge(fls_0b, feats_0b, "level", 10.0),
            "blok1_log_rasio_a10": _eval_ridge(fls_b1, feats_b1, "log_rasio", 10.0),
            "alpha_sensitivity_h1": alpha_grid,
        }
    return hasil


def jalankan_l15_interaksi_dan_nonlinear(cfg: Dict[str, Any], df_h: pd.DataFrame) -> Dict[str, Any]:
    """
    Butir 2: Ulangi L15 (Mode B — BUKAN OPERASIONAL) dengan:
    (a) Ridge Interaksi (P_lag_0 x Q_lag_0, P_lag_0 x API_085, P_lag_0^2)
    (b) LightGBM Nonlinear
    + Matriks jumlah kejadian empiris per sel (Q(t), P) & penandaan EKSTRAPOLASI (n < 5).
    """
    out: Dict[str, Any] = {}
    p_grid = [0.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    p_bins = [
        ("0mm", -0.1, 0.5),
        ("5mm", 2.5, 7.5),
        ("10mm", 7.5, 15.0),
        ("20mm", 15.0, 35.0),
        ("50mm", 35.0, 75.0),
        ("100mm", 75.0, 1e9),
    ]

    for sh, sh_lbl in [(1, "shift_+1_utama"), (0, "shift_0_bersyarat")]:
        df_s, _ = bangun_fitur_f2_kausal(df_h, jendela=7, gpm_shift=sh, pakai_hujan=True)
        tr_s, _ = ambil_uji_lama(df_s, cfg)

        q_arr = tr_s["debit_t"].to_numpy()
        p_arr = tr_s["P_lag_0"].to_numpy()
        dq = tr_s["Q_t+1"].to_numpy() - q_arr
        med_api = float(np.median(tr_s["API_085"].to_numpy()))

        q_p25, q_p50, q_p75, q_p90 = [float(np.percentile(q_arr, p)) for p in (25, 50, 75, 90)]
        q_levels = [
            (f"Q_P25 ({q_p25:.1f})", q_p25),
            (f"Q_P50 ({q_p50:.1f})", q_p50),
            (f"Q_P75 ({q_p75:.1f})", q_p75),
            (f"Q_P90 ({q_p90:.1f})", q_p90),
        ]
        # Batas bin non-tumpang-tindih berpusat di 4 level Q
        q_m1 = 0.5 * (q_p25 + q_p50)
        q_m2 = 0.5 * (q_p50 + q_p75)
        q_m3 = 0.5 * (q_p75 + q_p90)
        q_bin_edges = [(-1e9, q_m1), (q_m1, q_m2), (q_m2, q_m3), (q_m3, 1e9)]

        # 1. Hitung matriks jumlah kejadian per sel & tanda ekstrapolasi
        counts_tbl: Dict[str, Dict[str, Any]] = {}
        for (q_lbl, _), (q_lo, q_hi) in zip(q_levels, q_bin_edges):
            counts_tbl[q_lbl] = {}
            mq = (q_arr > q_lo) & (q_arr <= q_hi)
            for p_lbl, p_lo, p_hi in p_bins:
                mp = (p_arr > p_lo) & (p_arr <= p_hi)
                n_cell = int(np.sum(mq & mp))
                status = "EKSTRAPOLASI" if n_cell < 5 else ("JARANG" if n_cell < 15 else "CUKUP")
                counts_tbl[q_lbl][p_lbl] = {"n": n_cell, "status": status}

        # 2. Siapkan fitur Ridge Interaksi & LightGBM Nonlinear
        def _build_inter_X(p0, p1, p2, api, q0) -> np.ndarray:
            return np.column_stack([
                p0, p1, p2, api, q0,
                p0 * q0,
                p0 * api,
                p0 ** 2,
            ])

        X_inter = _build_inter_X(
            tr_s["P_lag_0"].to_numpy(),
            tr_s["P_lag_1"].to_numpy(),
            tr_s["P_lag_2"].to_numpy(),
            tr_s["API_085"].to_numpy(),
            tr_s["Q_lag_0"].to_numpy(),
        )
        X_lgb = tr_s[["P_lag_0", "P_lag_1", "P_lag_2", "API_085", "Q_lag_0"]].to_numpy()

        # Titik grid skenario (4 Q x 6 P = 24 titik)
        grid_inter, grid_lgb = [], []
        for _, q0 in q_levels:
            for p0 in p_grid:
                grid_inter.append([p0, 0.0, 0.0, med_api, q0, p0 * q0, p0 * med_api, p0 ** 2])
                grid_lgb.append([p0, 0.0, 0.0, med_api, q0])
        grid_inter = np.array(grid_inter, dtype=float)
        grid_lgb = np.array(grid_lgb, dtype=float)

        # Fit penuh (estimasi titik)
        sc_full = StandardScaler()
        rg_full = Ridge(alpha=10.0, random_state=42).fit(sc_full.fit_transform(X_inter), dq)
        pred_inter_full = rg_full.predict(sc_full.transform(grid_inter))

        lgb_params = dict(
            n_estimators=150, max_depth=4, num_leaves=12, min_child_samples=20,
            learning_rate=0.05, subsample=0.8, random_state=42, verbose=-1,
        )
        lgb_full = LGBMRegressor(**lgb_params).fit(X_lgb, dq)
        pred_lgb_full = lgb_full.predict(grid_lgb)

        # Block bootstrap 14 hari untuk CI 95%
        rng = np.random.default_rng(42)
        n_tr = len(dq)
        boot_inter = np.zeros((300, len(grid_inter)))
        for b in range(300):
            idx = _block_boot_indices(n_tr, 14, rng)
            sc_b = StandardScaler()
            rg_b = Ridge(alpha=10.0, random_state=42).fit(sc_b.fit_transform(X_inter[idx]), dq[idx])
            boot_inter[b] = rg_b.predict(sc_b.transform(grid_inter))

        boot_lgb = np.zeros((150, len(grid_lgb)))
        for b in range(150):
            idx = _block_boot_indices(n_tr, 14, rng)
            m_b = LGBMRegressor(**{**lgb_params, "random_state": 42 + b}).fit(X_lgb[idx], dq[idx])
            boot_lgb[b] = m_b.predict(grid_lgb)

        def _format_tbl(pred_pt: np.ndarray, boot_mat: np.ndarray) -> Dict[str, Dict[str, str]]:
            tbl: Dict[str, Dict[str, str]] = {}
            k = 0
            for q_lbl, _ in q_levels:
                tbl[q_lbl] = {}
                for p0 in p_grid:
                    p_lbl = f"{int(p0)}mm"
                    lo, hi = np.percentile(boot_mat[:, k], [2.5, 97.5])
                    n_c = counts_tbl[q_lbl][p_lbl]["n"]
                    st = counts_tbl[q_lbl][p_lbl]["status"]
                    tag = " [EKSTRAP]" if st == "EKSTRAPOLASI" else (" [jarang]" if st == "JARANG" else "")
                    tbl[q_lbl][p_lbl] = f"{pred_pt[k]:+.1f} [{lo:+.1f}, {hi:+.1f}] (n={n_c}){tag}"
                    k += 1
            return tbl

        out[sh_lbl] = {
            "n_train": n_tr,
            "P_max_latih_mm": round(float(np.max(p_arr)), 2),
            "P_P99_latih_mm": round(float(np.percentile(p_arr, 99)), 2),
            "median_API_085": round(med_api, 2),
            "q_bin_batas": {"m1": round(q_m1, 1), "m2": round(q_m2, 1), "m3": round(q_m3, 1)},
            "jumlah_kejadian_per_sel": counts_tbl,
            "L15_Ridge_Interaksi": _format_tbl(pred_inter_full, boot_inter),
            "L15_LightGBM_Nonlinear": _format_tbl(pred_lgb_full, boot_lgb),
        }
    return out


def bersihkan_klaim_registry(root_v2: Path) -> None:
    """Butir 3: Hapus klaim waktu konsentrasi dari registry.csv."""
    reg_path = root_v2 / "results" / "registry.csv"
    df_reg = pd.read_csv(reg_path, dtype=str)
    mask = df_reg["exp_id"] == "EXP_part12"
    if mask.any():
        val = df_reg.loc[mask, "hyperparameter_terbaik"].iloc[0]
        if isinstance(val, str) and "waktu konsentrasi" in val.lower():
            d = json.loads(val)
            d.pop("penjelasan_fisik", None)
            d["catatan_shift"] = (
                "shift=0 menempatkan hujan berlabel hari t di P_lag_0 "
                "(bersyarat, menunggu konfirmasi batas hari UTC vs WIB); "
                "shift=+1 hanya memakai hujan s.d. t-1 (aman kausal)."
            )
            df_reg.loc[mask, "hyperparameter_terbaik"] = json.dumps(d, ensure_ascii=False)
            df_reg.to_csv(reg_path, index=False)


def main() -> None:
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    df_h = muat_data_harian_kausal(cfg, include_pda_2014=False)

    print("=== BLOK 1b — BUTIR 1: AUDIT SELISIH RIDGE BLOK 0b vs BLOK 1 ===")
    b1 = audit_selisih_ridge(cfg, df_h)
    for k, v in b1.items():
        print(f"  {k}: n0b={v['n_tot_blok0b']}, nb1={v['n_tot_blok1']}, tgl_sama={v['tanggal_sama_persis']}, fitur_sama={v['fitur_sama_persis']}")
        print(f"    level    (Blok 0b, alpha=10): {v['blok0b_level_a10']}")
        print(f"    log_rasio(Blok 1 , alpha=10): {v['blok1_log_rasio_a10']}")

    print("\n=== BLOK 1b — BUTIR 2: L15 INTERAKSI (RIDGE) & NONLINEAR (LIGHTGBM) + JUMLAH SEL ===")
    b2 = jalankan_l15_interaksi_dan_nonlinear(cfg, df_h)
    for sh_lbl, d in b2.items():
        print(f"\n  [{sh_lbl}] n={d['n_train']} | P_P99={d['P_P99_latih_mm']} mm | P_max={d['P_max_latih_mm']} mm")
        print("  --- Ridge Interaksi (P*Q, P*API, P^2) ---")
        for q_lbl, row in d["L15_Ridge_Interaksi"].items():
            print(f"    {q_lbl:<15}: " + " | ".join(f"{k}={v}" for k, v in row.items()))
        print("  --- LightGBM Nonlinear ---")
        for q_lbl, row in d["L15_LightGBM_Nonlinear"].items():
            print(f"    {q_lbl:<15}: " + " | ".join(f"{k}={v}" for k, v in row.items()))

    print("\n=== BLOK 1b — BUTIR 3: BERSIHKAN KLAIM WAKTU KONSENTRASI DI REGISTRY ===")
    bersihkan_klaim_registry(ROOT_V2)
    print("  Selesai membersihkan EXP_part12 di registry.csv.")

    out_path = ROOT_V2 / "results" / "blok1b_ringkasan.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"butir_1_selisih_ridge": b1, "butir_2_l15_interaksi_nonlinear": b2}, f, indent=2, ensure_ascii=False)
    print(f"\nRingkasan Blok 1b disimpan ke {out_path}")


if __name__ == "__main__":
    main()
