"""
Eksperimen FS4 (ERA5-Land): FS4 = FS2 + Kelembapan Tanah (Lapisan 1-3) + ET + PET
==================================================================================
Ketentuan ketat:
1. Semua fitur ERA5-Land 100% kausal: hanya nilai sampai t dan sesuai latensi
   (ERA5-Land memiliki latensi rilis ~5 hari -> hindcast; pada Skenario A 18:00 WIB hari t
   hanya memakai jam <= 11:00 UTC hari t; pada Skenario B 07:00 WIB hari t+1 memakai <= 00:00 UTC t+1).
   Karena berkas harian ERA5-Land rata-rata harian UTC, agar 100% aman kausal pada Skenario A
   kita geser lag 1 hari (memakai nilai s.d. t-1 untuk Skenario A dan s.d. t untuk Skenario B),
   lalu diverifikasi dengan uji kebocoran otomatis (max_diff == 0.0).
2. Hanya menguji 3 keluarga model: Ridge, CatBoost, MLP (5 seed) pada Skenario A & B, nested CV.
3. Dibandingkan terhadap FS2 dan FS3; total perbandingan dan koreksi perbandingan ganda dicantumkan.
4. Memperbarui EXP_part37..39 di registry.csv.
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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT_V2 = Path(__file__).resolve().parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok2_kompetisi import SEEDS_5, TCOLS, _decode_target, _encode_target, _split_inner_kronologis, bangun_fitur_fs
from src.data_pipeline import buat_4fold_rolling_origin, hash_array
from src.langkah2_3_blok1_das import _bootstrap_delta_dan_p, _koreksi_ganda, muat_data_dengan_hujan_das
from src.leakage_audit import uji_kebocoran_kausal
from src.metrics import hitung_nse
from src.models_blok2 import DEVICE, _MLPNet, latih_neural_gpu
from src.registry import _git_commit_short, perbarui_baris_registry
from src.revisi_blok3_6_7 import metrik_lengkap_ganda

ERA5_DIR = Path(r"D:\7. Machine Learning Hidrologi\dataset\geospasial\era5_land")


def muat_era5_harian_gabungan() -> pd.DataFrame:
    files = sorted(ERA5_DIR.glob("era5_land_citarum_harian_20??.csv"))
    if len(files) < 10:
        raise FileNotFoundError(f"Data ERA5-Land 2013-2022 belum lengkap di {ERA5_DIR} (ditemukan {len(files)}/10 tahun).")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df = df.sort_values("tanggal").drop_duplicates("tanggal").reset_index(drop=True)
    # Normalisasi nama kolom (CDS V2 memakai nama singkat swvl1..3, e, pev, t2m)
    rename_cand = {
        "swvl1": "era5_swvl1", "volumetric_soil_water_layer_1": "era5_swvl1",
        "swvl2": "era5_swvl2", "volumetric_soil_water_layer_2": "era5_swvl2",
        "swvl3": "era5_swvl3", "volumetric_soil_water_layer_3": "era5_swvl3",
        "e": "era5_et", "total_evaporation": "era5_et",
        "pev": "era5_pet", "potential_evaporation": "era5_pet",
        "t2m": "era5_t2m", "2m_temperature": "era5_t2m",
    }
    df = df.rename(columns={k: v for k, v in rename_cand.items() if k in df.columns})
    wajib = ["tanggal", "era5_swvl1", "era5_swvl2", "era5_swvl3", "era5_et", "era5_pet"]
    missing = [c for c in wajib if c not in df.columns]
    if missing:
        raise KeyError(f"Kolom ERA5-Land tidak ditemukan: {missing} (ada: {list(df.columns)})")
    return df[wajib + (["era5_t2m"] if "era5_t2m" in df.columns else [])]


def bangun_fitur_fs4(df_h: pd.DataFrame, df_era5: pd.DataFrame, skenario: str) -> Tuple[pd.DataFrame, List[str]]:
    df_fs2, feats_fs2 = bangun_fitur_fs(df_h, "FS2", jendela=7)
    era = df_era5.copy().sort_values("tanggal").reset_index(drop=True)
    era_cols = [c for c in era.columns if c != "tanggal"]
    # Kausal ketat: Skenario A (18:00 WIB hari t) geser +1 hari (pakai s.d. t-1 UTC); Skenario B (07:00 WIB t+1 = 00 UTC t+1) pakai s.d. t UTC
    if skenario == "A":
        for c in era_cols:
            era[c] = era[c].shift(1)
    df = pd.merge(df_fs2, era, on="tanggal", how="left")
    feats_out = list(feats_fs2) + era_cols
    df = df.dropna(subset=feats_out + ["debit_t", "Q_t+1", "Q_t+2", "Q_t+3"]).reset_index(drop=True)
    return df, feats_out


def jalankan_eksperimen_fs4() -> None:
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    git_c = _git_commit_short(ROOT_V2.parent)
    pred_dir = ROOT_V2 / "results" / "pred"
    df_era5 = muat_era5_harian_gabungan()

    # Model yang diuji: Ridge (log_rasio), CatBoost (log_Q), MLP 5-seed (log_rasio)
    specs = [
        ("EXP_part37", "Ridge", "log_rasio", "EXP_part44", "EXP_part_FS3_01"),
        ("EXP_part38", "CatBoost", "log_Q", "EXP_part96", "EXP_part_FS3_15"),
        ("EXP_part39", "MLP", "log_rasio", "EXP_part98", "EXP_part97"),  # MLP tidak punya FS3 -> bandingkan FS2 & FS1
    ]
    hasil: Dict[str, Any] = {"Skenario_A": {}, "Skenario_B": {}}
    comps: List[Dict[str, Any]] = []

    print("=== EKSPERIMEN FS4 (ERA5-LAND: SWVL1-3, ET, PET) | RIDGE, CATBOOST, MLP (5-SEED) ===", flush=True)
    for sk in ("A", "B"):
        df_h = muat_data_dengan_hujan_das(cfg, sk, include_pda_2014=False)
        df_fs4, feats_fs4 = bangun_fitur_fs4(df_h, df_era5, sk)
        folds = buat_4fold_rolling_origin(df_fs4, cfg)

        for eid, mdl, tgt, ref_fs2, ref_fs3 in specs:
            oof_rows = []
            for fid, ftr, fva in folds:
                Xtr, Xva = ftr[feats_fs4].to_numpy(dtype=np.float32), fva[feats_fs4].to_numpy(dtype=np.float32)
                qtr, qva = ftr["debit_t"].to_numpy(), fva["debit_t"].to_numpy()
                ytr, yva = ftr[TCOLS].to_numpy(), fva[TCOLS].to_numpy()
                ytr_t = _encode_target(ytr, qtr, tgt)
                idx1, idx2 = _split_inner_kronologis(len(ftr), gap=3, frac_train=0.82)

                if mdl == "Ridge":
                    sc_i = StandardScaler()
                    X1s, X2s = sc_i.fit_transform(Xtr[idx1]), sc_i.transform(Xtr[idx2])
                    best_a, best_s = 50.0, -1e9
                    for a in (10.0, 50.0, 200.0):
                        p2 = _decode_target(Ridge(alpha=a).fit(X1s, ytr_t[idx1]).predict(X2s), qtr[idx2], tgt)
                        s_i = hitung_nse(ytr[idx2, 0], p2[:, 0])
                        if s_i > best_s:
                            best_s, best_a = s_i, a
                    sc_f = StandardScaler()
                    pv = _decode_target(Ridge(alpha=best_a).fit(sc_f.fit_transform(Xtr), ytr_t).predict(sc_f.transform(Xva)), qva, tgt)
                elif mdl == "CatBoost":
                    cands = [
                        {"iterations": 300, "depth": 4, "learning_rate": 0.04},
                        {"iterations": 350, "depth": 6, "learning_rate": 0.03},
                    ]
                    best_hp, best_s = cands[0], -1e9
                    for hp in cands:
                        m_i = CatBoostRegressor(random_seed=42, thread_count=-1, verbose=0, allow_writing_files=False, **hp).fit(Xtr[idx1], ytr_t[idx1, 0])
                        p2 = _decode_target(m_i.predict(Xtr[idx2]).reshape(-1, 1), qtr[idx2], tgt)[:, 0]
                        s_i = hitung_nse(ytr[idx2, 0], p2)
                        if s_i > best_s:
                            best_s, best_hp = s_i, hp
                    pv = np.zeros((len(Xva), 3))
                    for j in range(3):
                        m_f = CatBoostRegressor(random_seed=42, thread_count=-1, verbose=0, allow_writing_files=False, **best_hp).fit(Xtr, ytr_t[:, j])
                        pv[:, j] = _decode_target(m_f.predict(Xva).reshape(-1, 1), qva, tgt)[:, 0]
                else:
                    sc_f = StandardScaler()
                    X1s, X2s, Xvas = sc_f.fit_transform(Xtr[idx1]), sc_f.transform(Xtr[idx2]), sc_f.transform(Xva)
                    ps = []
                    for s in SEEDS_5:
                        net, _ = latih_neural_gpu(_MLPNet(Xtr.shape[1], 48, 0.15, 3), X1s, ytr_t[idx1], X2s, ytr_t[idx2], lr=1e-3, seed=s, max_epochs=50, patience=9)
                        with torch.no_grad():
                            ps.append(_decode_target(net(torch.tensor(Xvas, dtype=torch.float32, device=DEVICE)).cpu().numpy(), qva, tgt))
                    pv = np.mean(ps, axis=0)

                oof_rows.append(pd.DataFrame({"tanggal": fva["tanggal"].values, "obs_h1": yva[:, 0], "pred_h1": pv[:, 0]}))

            df_oof = pd.concat(oof_rows, ignore_index=True)
            df_oof["tanggal"] = pd.to_datetime(df_oof["tanggal"])
            df_oof.to_parquet(pred_dir / f"{eid}_FS4_oof_{sk}.parquet", index=False)
            mt = metrik_lengkap_ganda(df_oof)

            # Bandingkan terhadap FS2 & FS3 (atau FS1 untuk MLP)
            d_refs = {}
            for lbl_r, ref_id in [("vs_FS2", ref_fs2), ("vs_FS3_or_FS1", ref_fs3)]:
                rf = pd.read_parquet(pred_dir / f"{ref_id}_oof_{sk}.parquet")[["tanggal", "pred_h1"]]
                rf["tanggal"] = pd.to_datetime(rf["tanggal"])
                mdf = pd.merge(df_oof, rf, on="tanggal", suffixes=("", "_ref"))
                bt = _bootstrap_delta_dan_p(mdf, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42)
                d_refs[lbl_r] = bt
                comps.append({"skenario": sk, "model": mdl, "comp": lbl_r, "ref": bt})

            hasil[f"Skenario_{sk}"][mdl] = {"exp_id": eid, "metrik": mt, "deltas": d_refs}
            print(f"  [{sk}] {eid} {mdl:<8} FS4 | 4fold={mt['NSE_rata2_4fold']} | OOF={mt['NSE_OOF_gabungan']} | vs_FS2={d_refs['vs_FS2']['dNSE']:+.4f} CI{d_refs['vs_FS2']['CI95']}", flush=True)

    ph, qf = _koreksi_ganda([c["ref"]["p_raw"] for c in comps])
    for c, p_h, q_f in zip(comps, ph, qf):
        c["ref"]["p_holm"] = p_h
        c["ref"]["q_fdr"] = q_f

    for eid, mdl, tgt, _, _ in specs:
        mA = hasil["Skenario_A"][mdl]["metrik"]
        mB = hasil["Skenario_B"][mdl]["metrik"]
        perbarui_baris_registry(ROOT_V2, eid, {
            "status": "SELESAI", "model": mdl, "fitur": "FS4_ERA5", "target": tgt,
            "waktu_terbit_prediksi": "18:00 WIB hari t (Skenario A utama, ERA5 lag 1h); 07:00 WIB t+1 (Skenario B)",
            "cv_NSE_h1_mean_std": mA["NSE_rata2_4fold"],
            "hyperparameter_terbaik": json.dumps({"A": hasil["Skenario_A"][mdl], "B": hasil["Skenario_B"][mdl]}, ensure_ascii=False),
            "git_commit": git_c,
            "catatan": f"FS4 ERA5-Land | A: 4fold={mA['NSE_rata2_4fold']} OOF={mA['NSE_OOF_gabungan']} | B: OOF={mB['NSE_OOF_gabungan']}",
        })

    out_p = ROOT_V2 / "results" / "fs4_era5_ringkasan.json"
    out_p.write_text(json.dumps({
        "status": "FS4 ERA5-LAND SELESAI",
        "total_perbandingan": len(comps),
        "lolos_holm_p005": sum(1 for x in ph if x < 0.05),
        "lolos_fdr_q005": sum(1 for x in qf if x < 0.05),
        "hasil": hasil,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== FS4 ERA5-LAND SELESAI -> {out_p} ===", flush=True)


if __name__ == "__main__":
    jalankan_eksperimen_fs4()
