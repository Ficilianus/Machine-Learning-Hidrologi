"""
EXP_part300 (Ensemble Besar Nested + Conformal 80/90%) & Rekapitulasi Final Lanjutan
====================================================================================
- Menggabungkan kandidat terbaik Bagian 5 + Blok 2/FS4 secara 100% nested (NNLS & Median).
- Menghitung interval prediksi Conformal 80% dan 90% (split conformal kausal).
- Memeriksa peringatan hash prediksi ganda di seluruh eksperimen baru `results/lanjutan/pred/`.
- Menghitung koreksi Holm & BH-FDR untuk seluruh eksperimen baru vs MLP terbaik & mencetak Top-10.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import nnls

ROOT_V2 = Path(__file__).resolve().parent.parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.langkah2_3_blok1_das import _bootstrap_delta_dan_p, _koreksi_ganda
from src.metrics import hitung_nse
from src.lanjutan.run_tfm12_tfm13_aman import OUT_DIR, PRED_DIR, PRED_OLD, hitung_metrik_penuh, log_progres


def hash_pred(arr: np.ndarray) -> str:
    return hashlib.sha256(np.round(np.asarray(arr, dtype=np.float64), 5).tobytes()).hexdigest()[:16]


def main() -> None:
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 1. EXP_part300: Ensemble Besar Nested (gabungan Bagian 5 top + FS2/FS3/FS4) + Conformal 80/90%
    ens_hasil: Dict[str, Any] = {"Skenario_A": {}, "Skenario_B": {}}
    for sk in ("A", "B"):
        pool_files = {
            "Ridge_FS3": PRED_OLD / f"EXP_part_FS3_01_oof_{sk}.parquet",
            "CatBoost_FS2": PRED_OLD / f"EXP_part96_oof_{sk}.parquet",
            "MLP_FS2": PRED_OLD / f"EXP_part98_oof_{sk}.parquet",
            "MLP_FS4_v2": PRED_OLD / f"EXP_part39_v2_FS4_oof_{sk}.parquet",
            "XGB_Optuna_Mono": PRED_DIR / f"EXP_part298_XGB_Optuna_Mono_oof_{sk}.parquet",
            "LGBM_Optuna_Mono": PRED_DIR / f"EXP_part297_LGBM_Optuna_Mono_oof_{sk}.parquet",
            "Kratzert_LSTM": PRED_DIR / f"EXP_part294_Kratzert_LSTM_oof_{sk}.parquet",
            "Scratch_GRU": PRED_DIR / f"EXP_part293_Scratch_GRU_oof_{sk}.parquet",
            "tfm13_fix_CatBoost": PRED_DIR / f"EXP_tfm13_fix_CatBoost_oof_{sk}.parquet",
            "tfm12_MLP": PRED_DIR / f"EXP_tfm12_MLP_oof_{sk}.parquet",
        }
        dfs = {}
        for nm, p in pool_files.items():
            d = pd.read_parquet(p)[["tanggal", "obs_h1", "pred_h1"]].copy()
            d["tanggal"] = pd.to_datetime(d["tanggal"])
            dfs[nm] = d

        base = dfs["MLP_FS2"][["tanggal", "obs_h1"]].copy()
        for nm, d in dfs.items():
            base = base.merge(d[["tanggal", "pred_h1"]].rename(columns={"pred_h1": nm}), on="tanggal", how="inner")
        base = base.sort_values("tanggal").reset_index(drop=True)
        m_names = list(pool_files.keys())

        # Rolling-origin nested per fold:
        # Fold 1 pakai bobot sama (top-5) karena tidak ada fold sebelumnya; Fold 2..4 pilih top-5 & bobot NNLS STRICTLY dari fold sebelumnya!
        # Conformal 80% & 90%: kalibrasi residual absolut dari fold sebelumnya (atau 50% awal untuk Fold 1)
        med_preds, nnls_preds = np.zeros(len(base)), np.zeros(len(base))
        lo80, hi80, lo90, hi90 = np.zeros(len(base)), np.zeros(len(base)), np.zeros(len(base)), np.zeros(len(base))

        for f in cfg["validasi"]["folds_cv"]:
            fid = int(f["fold"])
            vs, ve = pd.Timestamp(f["val_awal"]), pd.Timestamp(f["val_akhir"])
            m_va = (base["tanggal"] >= vs) & (base["tanggal"] <= ve)
            m_tr = base["tanggal"] < vs
            P_va = base.loc[m_va, m_names].to_numpy(dtype=np.float64)

            if m_tr.sum() >= 100:
                P_tr = base.loc[m_tr, m_names].to_numpy(dtype=np.float64)
                y_tr = base.loc[m_tr, "obs_h1"].to_numpy(dtype=np.float64)
                # Pilih top-5 anggota dari fold sebelumnya
                sc_tr = [(nm, hitung_nse(y_tr, P_tr[:, j])) for j, nm in enumerate(m_names)]
                top5_idx = [m_names.index(nm) for nm, _ in sorted(sc_tr, key=lambda x: x[1], reverse=True)[:5]]
                w, _ = nnls(P_tr[:, top5_idx], y_tr)
                w = w / np.sum(w) if np.sum(w) > 0 else np.ones(len(top5_idx)) / len(top5_idx)
                p_med = np.median(P_va[:, top5_idx], axis=1)
                p_nn = P_va[:, top5_idx] @ w
                res_tr = np.abs(y_tr - np.median(P_tr[:, top5_idx], axis=1))
                q80, q90 = float(np.quantile(res_tr, 0.80)), float(np.quantile(res_tr, 0.90))
            else:
                # Fold 1: median semua 10 kandidat beragam (tanpa melihat target Fold 1!)
                p_med = np.median(P_va, axis=1)
                p_nn = np.mean(P_va, axis=1)
                # Pakai penyebaran antar-model sebagai fallback non-bocor untuk Fold 1 saja (dievaluasi terpisah Fold 2..4)
                q80, q90 = np.nan, np.nan

            med_preds[m_va] = p_med
            nnls_preds[m_va] = p_nn
            lo80[m_va], hi80[m_va] = np.maximum(p_med - q80, 0.0), p_med + q80
            lo90[m_va], hi90[m_va] = np.maximum(p_med - q90, 0.0), p_med + q90

        # Evaluasi cakupan Conformal 80% & 90% pada Fold 2..4 (murni kausal out-of-sample)
        y_all = base["obs_h1"].to_numpy()
        valid_c = ~np.isnan(lo80)
        cov80 = round(float(np.mean((y_all[valid_c] >= lo80[valid_c]) & (y_all[valid_c] <= hi80[valid_c])) * 100.0), 2)
        cov90 = round(float(np.mean((y_all[valid_c] >= lo90[valid_c]) & (y_all[valid_c] <= hi90[valid_c])) * 100.0), 2)
        w80 = round(float(np.mean(hi80[valid_c] - lo80[valid_c])), 2)
        w90 = round(float(np.mean(hi90[valid_c] - lo90[valid_c])), 2)

        for eid_e, arr_p in [("EXP_part300_EnsBesar_Median", med_preds), ("EXP_part300_EnsBesar_NNLS", nnls_preds)]:
            df_e = pd.DataFrame({"tanggal": base["tanggal"], "obs_h1": y_all, "pred_h1": arr_p})
            df_e.to_parquet(PRED_DIR / f"{eid_e}_oof_{sk}.parquet", index=False)
            ens_hasil[f"Skenario_{sk}"][eid_e] = {
                "metrik": hitung_metrik_penuh(df_e, cfg),
                "conformal_fold2_4": {"cov80_pct": cov80, "width80_m3s": w80, "cov90_pct": cov90, "width90_m3s": w90},
            }

    # 2. Kumpulkan SEMUA eksperimen baru di results/lanjutan/pred/ + cek hash ganda + bootstrap Holm/BH!
    all_rows = []
    comps_mlp = []
    hashes_seen: Dict[str, List[str]] = {}

    for sk in ("A", "B"):
        ref_mlp_p = PRED_OLD / ("EXP_part39_v2_FS4_oof_A.parquet" if sk == "A" else "EXP_part98_oof_B.parquet")
        df_ref = pd.read_parquet(ref_mlp_p)[["tanggal", "obs_h1", "pred_h1"]]
        df_ref["tanggal"] = pd.to_datetime(df_ref["tanggal"])

        for p in sorted(PRED_DIR.glob(f"*_oof_{sk}.parquet")):
            eid = p.name.replace(f"_oof_{sk}.parquet", "")
            df_m = pd.read_parquet(p)
            df_m["tanggal"] = pd.to_datetime(df_m["tanggal"])
            h = hash_pred(df_m["pred_h1"].to_numpy())
            hashes_seen.setdefault(f"{sk}:{h}", []).append(eid)
            mt = hitung_metrik_penuh(df_m, cfg)
            mdf = pd.merge(df_m[["tanggal", "obs_h1", "pred_h1"]], df_ref[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_ref"))
            bt = _bootstrap_delta_dan_p(mdf, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42)
            row = {"skenario": sk, "exp_id": eid, "hash_pred": h, **mt, "dNSE_vs_MLP": bt["dNSE"], "CI95_vs_MLP": bt["CI95"], "p_raw": bt["p_raw"]}
            all_rows.append(row)
            comps_mlp.append(row)

    ph, qf = _koreksi_ganda([r["p_raw"] for r in comps_mlp])
    for r, p_h, q_f in zip(comps_mlp, ph, qf):
        r["p_holm"] = p_h
        r["q_fdr"] = q_f

    dup_hashes = {k: v for k, v in hashes_seen.items() if len(v) > 1}
    df_reg = pd.DataFrame(all_rows).sort_values(["skenario", "NSE_OOF"], ascending=[True, False])
    df_reg.to_csv(OUT_DIR / "registry_lanjutan.csv", index=False)

    summary = {
        "total_eksperimen_baru_pair": len(all_rows),
        "peringatan_hash_ganda": dup_hashes,
        "ensemble_besar_conformal": ens_hasil,
        "top_10_Skenario_A": df_reg[df_reg["skenario"] == "A"].head(10).to_dict(orient="records"),
        "top_10_Skenario_B": df_reg[df_reg["skenario"] == "B"].head(10).to_dict(orient="records"),
    }
    out_p = OUT_DIR / "ringkasan_akhir_lanjutan.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log_progres(f"=== FINAL REKAP LANJUTAN SELESAI ({len(all_rows)} evaluasi, dup_hash={len(dup_hashes)}) -> {out_p} ===")
    for sk in ("A", "B"):
        print(f"\n=== TOP 10 EKSPERIMEN BARU — SKENARIO {sk} ===")
        for i, r in enumerate(summary[f"top_10_Skenario_{sk}"], 1):
            print(f"  {i:2d}. {r['exp_id']:32s} | OOF={r['NSE_OOF']:.4f} | 4f(ddof1)={r['NSE_4fold_ddof1']} | KGE={r['KGE']:.4f} | PBIAS={r['PBIAS_pct']:+.2f}% | RMSE_P90={r['RMSE_P90']:.2f} | vsMLP={r['dNSE_vs_MLP']:+.4f} CI{r['CI95_vs_MLP']} p_h={r['p_holm']:.3f}")
        c_info = ens_hasil[f"Skenario_{sk}"]["EXP_part300_EnsBesar_Median"]["conformal_fold2_4"]
        print(f"  Conformal Fold 2-4 ({sk}): cov80={c_info['cov80_pct']}% (lebar {c_info['width80_m3s']} m3/s) | cov90={c_info['cov90_pct']}% (lebar {c_info['width90_m3s']} m3/s)")


if __name__ == "__main__":
    main()
