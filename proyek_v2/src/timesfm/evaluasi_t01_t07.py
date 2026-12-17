"""
Evaluasi Lengkap T01-T07 (Skenario A & B) — Metrik Lengkap, Bootstrap CI 95%, Holm & BH-FDR
============================================================================================
- Metrik: NSE OOF, mean+-SD 4-fold, KGE, PBIAS, RMSE, RMSE_P90 (m3/s, h=1, target asli).
- Pembanding: Persistence, MLP FS2 (EXP_part98), MLP FS4 v2 (EXP_part39_v2 Run 1).
- ΔNSE terhadap MLP terbaik (MLP FS4 v2 di A: OOF 0.8473; MLP FS2 di B: OOF 0.8858)
  dengan block bootstrap (14 hari, 1000 ulangan, seed 42), koreksi Holm & BH untuk seluruh m=14 perbandingan.
- Mencatat versi paket, hash SHA-256 skrip & data, serta catatan tumpang tindih Skenario B.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

ROOT_V2 = Path(__file__).resolve().parent.parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.langkah2_3_blok1_das import IMERG_DAS_CSV, _bootstrap_delta_dan_p, _koreksi_ganda, muat_data_dengan_hujan_das
from src.metrics import hitung_kge, hitung_nse


def hitung_rmse(obs: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(obs, dtype=float) - np.asarray(pred, dtype=float)) ** 2)))


def hitung_pbias(obs: np.ndarray, pred: np.ndarray) -> float:
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    s = float(np.sum(obs))
    return float(100.0 * np.sum(pred - obs) / s) if s != 0.0 else float("nan")

OUT_DIR = ROOT_V2 / "results" / "timesfm"
OOF_DIR = OUT_DIR / "oof"
PRED_OLD = ROOT_V2 / "results" / "pred"
ERA5_DIR = Path(r"D:\7. Machine Learning Hidrologi\dataset\geospasial\era5_land")

MODELS = ["T01", "T02", "T03", "T04", "T05", "T06", "T07"]


def _sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "N/A"


def hitung_semua_metrik(df_oof: pd.DataFrame) -> Dict[str, Any]:
    y = df_oof["obs_h1"].to_numpy(dtype=np.float64)
    p = df_oof["pred_h1"].to_numpy(dtype=np.float64)
    p90 = float(np.percentile(y, 90))
    m90 = y >= p90

    # 4-fold mean +- SD
    f_nses = []
    for fid in sorted(df_oof["fold"].unique()):
        sub = df_oof[df_oof["fold"] == fid]
        f_nses.append(float(hitung_nse(sub["obs_h1"].to_numpy(), sub["pred_h1"].to_numpy())))
    f_mean = float(np.mean(f_nses))
    f_sd = float(np.std(f_nses, ddof=1))

    return {
        "n_hari": int(len(df_oof)),
        "NSE_OOF": round(float(hitung_nse(y, p)), 4),
        "NSE_4fold_mean": round(f_mean, 4),
        "NSE_4fold_sd": round(f_sd, 4),
        "NSE_4fold_str": f"{f_mean:.4f} +- {f_sd:.4f}",
        "NSE_per_fold": [round(x, 4) for x in f_nses],
        "KGE": round(float(hitung_kge(y, p)), 4),
        "PBIAS_pct": round(float(hitung_pbias(y, p)), 2),
        "RMSE": round(float(hitung_rmse(y, p)), 2),
        "RMSE_P90": round(float(hitung_rmse(y[m90], p[m90])), 2),
        "ambang_P90_m3s": round(p90, 2),
    }


def tambahkan_kolom_fold(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    d = df.copy()
    d["tanggal"] = pd.to_datetime(d["tanggal"])
    d["fold"] = 0
    for f in cfg["validasi"]["folds_cv"]:
        m = (d["tanggal"] >= pd.Timestamp(f["val_awal"])) & (d["tanggal"] <= pd.Timestamp(f["val_akhir"]))
        d.loc[m, "fold"] = int(f["fold"])
    return d


def main() -> None:
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Muat pembanding resmi
    df_h_a = muat_data_dengan_hujan_das(cfg, "A", include_pda_2014=False)
    q_map = dict(zip(pd.to_datetime(df_h_a["tanggal"]), df_h_a["debit_target"]))

    refs: Dict[str, Dict[str, pd.DataFrame]] = {"A": {}, "B": {}}
    ref_metrics: Dict[str, Dict[str, Any]] = {"A": {}, "B": {}}
    mlp_terbaik_id: Dict[str, str] = {}

    for sk in ("A", "B"):
        df_fs2 = tambahkan_kolom_fold(pd.read_parquet(PRED_OLD / f"EXP_part98_oof_{sk}.parquet"), cfg)
        df_fs4 = tambahkan_kolom_fold(pd.read_parquet(PRED_OLD / f"EXP_part39_v2_FS4_oof_{sk}.parquet"), cfg)
        df_pers = df_fs2[["tanggal", "obs_h1", "fold"]].copy()
        df_pers["pred_h1"] = df_pers["tanggal"].map(q_map).astype(float)

        refs[sk] = {"Persistence": df_pers, "MLP_FS2": df_fs2, "MLP_FS4_v2": df_fs4}
        for rname, rdf in refs[sk].items():
            ref_metrics[sk][rname] = hitung_semua_metrik(rdf)

        # Pilih MLP terbaik di skenario ini berdasarkan OOF (FS2 vs FS4 v2)
        if ref_metrics[sk]["MLP_FS4_v2"]["NSE_OOF"] >= ref_metrics[sk]["MLP_FS2"]["NSE_OOF"]:
            mlp_terbaik_id[sk] = "MLP_FS4_v2"
        else:
            mlp_terbaik_id[sk] = "MLP_FS2"

    hasil_model: Dict[str, Dict[str, Any]] = {"A": {}, "B": {}}
    comps_mlp: List[Dict[str, Any]] = []
    comps_pers: List[Dict[str, Any]] = []

    for sk in ("A", "B"):
        best_mlp_name = mlp_terbaik_id[sk]
        df_best_mlp = refs[sk][best_mlp_name]
        df_pers = refs[sk]["Persistence"]

        for mid in MODELS:
            oof_p = OOF_DIR / f"{mid}_oof_{sk}.parquet"
            if not oof_p.exists():
                hasil_model[sk][mid] = {"status": "BELUM_ADA"}
                continue
            df_m = tambahkan_kolom_fold(pd.read_parquet(oof_p), cfg)
            mt = hitung_semua_metrik(df_m)
            ctxs = [int(df_m[df_m["fold"] == k]["context_terpilih"].iloc[0]) for k in (1, 2, 3, 4)]

            # Bootstrap vs MLP terbaik & vs Persistence
            m_mlp = pd.merge(df_m[["tanggal", "obs_h1", "pred_h1"]], df_best_mlp[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_ref"))
            bt_mlp = _bootstrap_delta_dan_p(m_mlp, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42)
            comps_mlp.append({"sk": sk, "mid": mid, "bt": bt_mlp})

            m_pers = pd.merge(df_m[["tanggal", "obs_h1", "pred_h1"]], df_pers[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_ref"))
            bt_pers = _bootstrap_delta_dan_p(m_pers, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42)
            comps_pers.append({"sk": sk, "mid": mid, "bt": bt_pers})

            hasil_model[sk][mid] = {
                "status": "SELESAI",
                "context_per_fold": ctxs,
                "metrik": mt,
                f"vs_{best_mlp_name}": bt_mlp,
                "vs_Persistence": bt_pers,
            }

    # Koreksi Holm & BH-FDR untuk seluruh perbandingan vs MLP terbaik (m = 14)
    if comps_mlp:
        ph, qf = _koreksi_ganda([c["bt"]["p_raw"] for c in comps_mlp])
        for c, p_h, q_f in zip(comps_mlp, ph, qf):
            c["bt"]["p_holm"] = p_h
            c["bt"]["q_fdr"] = q_f

    if comps_pers:
        ph_p, qf_p = _koreksi_ganda([c["bt"]["p_raw"] for c in comps_pers])
        for c, p_h, q_f in zip(comps_pers, ph_p, qf_p):
            c["bt"]["p_holm"] = p_h
            c["bt"]["q_fdr"] = q_f

    ringkasan = {
        "evaluasi_utama": "h=1, m3/s, target asli non-imputasi, 1.441 hari uji identik dengan EXP_part98",
        "mlp_terbaik_per_skenario": mlp_terbaik_id,
        "total_perbandingan_vs_mlp": len(comps_mlp),
        "pembanding": ref_metrics,
        "hasil_T01_T07": hasil_model,
        "tumpang_tindih_skenario_B": {
            "penjelasan": "Hujan Skenario B (07:00 WIB t s.d. 07:00 WIB t+1) berakhir tepat pada jam pembacaan muka air pertama target hari t+1 (07:00 WIB t+1), sedangkan target harian BWS adalah rata-rata pembacaan 07:00, 12:00, dan 18:00 WIB hari t+1.",
            "sensitivitas_rata2_12_18_WIB": "TIDAK TERSEDIA — arsip lokal BWS (folder MA/ dan PUBDEB/) hanya memuat tabel rata-rata harian (Tabel Besarnya Muka Air Harian & PUBDEB) tanpa pembacaan terpisah pukul 07:00, 12:00, dan 18:00 WIB.",
        },
        "versi_paket": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "timesfm": md.version("timesfm"),
            "peft": md.version("peft"),
            "huggingface_hub": md.version("huggingface_hub"),
            "numpy": md.version("numpy"),
            "pandas": md.version("pandas"),
        },
        "hashes_sha256": {
            "locked_config_T01_T07.json": _sha16(OUT_DIR / "locked_config_T01_T07.json"),
            "uji_batch_dan_kebocoran.py": _sha16(ROOT_V2 / "src" / "timesfm" / "uji_batch_dan_kebocoran.py"),
            "run_t01_t03.py": _sha16(ROOT_V2 / "src" / "timesfm" / "run_t01_t03.py"),
            "run_t04_t07.py": _sha16(ROOT_V2 / "src" / "timesfm" / "run_t04_t07.py"),
            "evaluasi_t01_t07.py": _sha16(Path(__file__)),
            "imerg_das_csv": _sha16(IMERG_DAS_CSV),
            "era5_A_csv": _sha16(ERA5_DIR / "era5_land_das_skenario_A_2013_2022.csv"),
            "era5_B_csv": _sha16(ERA5_DIR / "era5_land_das_skenario_B_2013_2022.csv"),
        },
    }

    out_p = OUT_DIR / "ringkasan_t01_t07.json"
    out_p.write_text(json.dumps(ringkasan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== EVALUASI T01-T07 SELESAI -> {out_p} ===", flush=True)
    for sk in ("A", "B"):
        print(f"\n--- Skenario {sk} (Pembanding MLP terbaik: {mlp_terbaik_id[sk]} OOF={ref_metrics[sk][mlp_terbaik_id[sk]]['NSE_OOF']}) ---")
        for mid in MODELS:
            r = hasil_model[sk][mid]
            if r["status"] != "SELESAI":
                continue
            m = r["metrik"]
            d = r[f"vs_{mlp_terbaik_id[sk]}"]
            print(f"  {mid} | OOF={m['NSE_OOF']:.4f} | 4fold={m['NSE_4fold_str']} | KGE={m['KGE']:.4f} | PBIAS={m['PBIAS_pct']:+.2f}% | RMSE={m['RMSE']:.2f} | RMSE_P90={m['RMSE_P90']:.2f} | vsMLP={d['dNSE']:+.4f} CI{d['CI95']} p_holm={d['p_holm']:.4f}")


if __name__ == "__main__":
    main()
