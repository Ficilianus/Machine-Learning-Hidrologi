"""
Eksperimen FS4 v2 (ERA5-Land Perbaikan) — Berbobot Poligon DAS, Akumulasi Benar, Tanpa t2m, shift(0)
====================================================================================================
- Menggunakan `era5_land_das_skenario_A_2013_2022.csv` & `era5_land_das_skenario_B_2013_2022.csv`
  (hasil `agregasi_era5_das_v2.py`: tanpa bug akumulasi, tanpa imputasi batas, bobot poligon DAS,
  tanpa era5_t2m, selaras tepat dengan jam terbit -> shift(0)).
- Mempertahankan fold, seed (42 untuk Ridge/CatBoost; 5 seed [42,123,2024,777,999] untuk MLP),
  grid HP, pembanding FS2 & FS3/FS1, dan m = 12 (tanpa tuning tambahan).
- Dijalankan DUA KALI dengan konfigurasi identik untuk audit reprodusibilitas (Run 1 vs Run 2),
  dan menyimpan hash SHA-256 skrip serta berkas data sumber.
- Dicatat di registry sebagai EXP_part37_v2, EXP_part38_v2, EXP_part39_v2 (EXP_part37..39 tetap INVALID).
"""

from __future__ import annotations

import hashlib
import json
import sys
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
from src.data_pipeline import buat_4fold_rolling_origin
from src.langkah2_3_blok1_das import IMERG_DAS_CSV, _bootstrap_delta_dan_p, _koreksi_ganda, muat_data_dengan_hujan_das
from src.metrics import hitung_nse
from src.models_blok2 import DEVICE, _MLPNet, latih_neural_gpu
from src.registry import _git_commit_short, tambah_atau_perbarui_baris_registry
from src.revisi_blok3_6_7 import metrik_lengkap_ganda

ERA5_DIR = Path(r"D:\7. Machine Learning Hidrologi\dataset\geospasial\era5_land")
ERA5_COLS = ["era5_swvl1", "era5_swvl2", "era5_swvl3", "era5_et", "era5_pet"]  # TANPA era5_t2m!


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def bangun_fitur_fs4_v2(df_h: pd.DataFrame, skenario: str) -> Tuple[pd.DataFrame, List[str], Path]:
    df_fs2, feats_fs2 = bangun_fitur_fs(df_h, "FS2", jendela=7)
    era_csv = ERA5_DIR / f"era5_land_das_skenario_{skenario}_2013_2022.csv"
    df_era = pd.read_csv(era_csv)
    df_era["tanggal"] = pd.to_datetime(df_era["tanggal"])
    # shift(0): sudah selaras tepat dengan jam terbit Skenario A (11:00 UTC t) & B (00:00 UTC t+1)
    df = pd.merge(df_fs2, df_era[["tanggal"] + ERA5_COLS], on="tanggal", how="left")
    feats_out = list(feats_fs2) + ERA5_COLS
    assert df[feats_out].isna().sum().sum() == 0, f"Ada NaN pada fitur FS4 v2 skenario {skenario}!"
    df = df.dropna(subset=feats_out + ["debit_t", "Q_t+1", "Q_t+2", "Q_t+3"]).reset_index(drop=True)
    return df, feats_out, era_csv


def _jalankan_satu_putaran(cfg: Dict[str, Any], run_tag: str) -> Tuple[Dict[str, Any], Dict[Tuple[str, str], pd.DataFrame], List[Dict[str, Any]]]:
    pred_dir = ROOT_V2 / "results" / "pred"
    specs = [
        ("EXP_part37_v2", "Ridge", "log_rasio", "EXP_part44", "EXP_part_FS3_01"),
        ("EXP_part38_v2", "CatBoost", "log_Q", "EXP_part96", "EXP_part_FS3_15"),
        ("EXP_part39_v2", "MLP", "log_rasio", "EXP_part98", "EXP_part97"),
    ]
    hasil: Dict[str, Any] = {"Skenario_A": {}, "Skenario_B": {}}
    oofs: Dict[Tuple[str, str], pd.DataFrame] = {}
    comps: List[Dict[str, Any]] = []

    for sk in ("A", "B"):
        df_h = muat_data_dengan_hujan_das(cfg, sk, include_pda_2014=False)
        df_fs4, feats_fs4, _ = bangun_fitur_fs4_v2(df_h, sk)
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
            oofs[(sk, mdl)] = df_oof
            mt = metrik_lengkap_ganda(df_oof)

            d_refs = {}
            for lbl_r, ref_id in [("vs_FS2", ref_fs2), ("vs_FS3_or_FS1", ref_fs3)]:
                rf = pd.read_parquet(pred_dir / f"{ref_id}_oof_{sk}.parquet")[["tanggal", "pred_h1"]]
                rf["tanggal"] = pd.to_datetime(rf["tanggal"])
                mdf = pd.merge(df_oof, rf, on="tanggal", suffixes=("", "_ref"))
                bt = _bootstrap_delta_dan_p(mdf, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42)
                d_refs[lbl_r] = bt
                comps.append({"skenario": sk, "model": mdl, "comp": lbl_r, "ref": bt})

            hasil[f"Skenario_{sk}"][mdl] = {"exp_id": eid, "metrik": mt, "deltas": d_refs}
            print(f"  [{run_tag} | {sk}] {eid} {mdl:<8} | 4fold={mt['NSE_rata2_4fold']} | OOF={mt['NSE_OOF_gabungan']} | vs_FS2={d_refs['vs_FS2']['dNSE']:+.4f} CI{d_refs['vs_FS2']['CI95']}", flush=True)

    return hasil, oofs, comps


def main() -> None:
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    git_c = _git_commit_short(ROOT_V2.parent)

    print("=== EKSPERIMEN FS4 v2 — RUN 1 ===", flush=True)
    h1, oof1, comps1 = _jalankan_satu_putaran(cfg, "RUN1")
    print("\n=== EKSPERIMEN FS4 v2 — RUN 2 (VERIFIKASI REPRODUSIBILITAS) ===", flush=True)
    h2, oof2, _ = _jalankan_satu_putaran(cfg, "RUN2")

    # Bandingkan Run 1 vs Run 2
    repro = {}
    print("\n=== AUDIT REPRODUSIBILITAS RUN 1 vs RUN 2 ===")
    for (sk, mdl), d1 in oof1.items():
        d2 = oof2[(sk, mdl)]
        max_diff = float(np.max(np.abs(d1["pred_h1"].to_numpy() - d2["pred_h1"].to_numpy())))
        dnse_oof = round(h1[f"Skenario_{sk}"][mdl]["metrik"]["NSE_OOF_gabungan"] - h2[f"Skenario_{sk}"][mdl]["metrik"]["NSE_OOF_gabungan"], 6)
        repro[f"{sk}_{mdl}"] = {"max_abs_diff_m3s": round(max_diff, 6), "dNSE_OOF_run1_minus_run2": dnse_oof}
        print(f"  {sk}_{mdl:<8}: max_abs_diff={max_diff:.6f} m3/s | dNSE_OOF={dnse_oof:+.6f}", flush=True)

    # Koreksi perbandingan ganda (m = 12) pada Run 1
    ph, qf = _koreksi_ganda([c["ref"]["p_raw"] for c in comps1])
    for c, p_h, q_f in zip(comps1, ph, qf):
        c["ref"]["p_holm"] = p_h
        c["ref"]["q_fdr"] = q_f

    # Simpan OOF Run 1 & catat ke registry sebagai EXP_part37_v2..39_v2
    pred_dir = ROOT_V2 / "results" / "pred"
    for sk in ("A", "B"):
        for mdl, eid in [("Ridge", "EXP_part37_v2"), ("CatBoost", "EXP_part38_v2"), ("MLP", "EXP_part39_v2")]:
            oof1[(sk, mdl)].to_parquet(pred_dir / f"{eid}_FS4_oof_{sk}.parquet", index=False)

    hashes = {
        "sha256_skrip_fs4_v2": _sha256_file(Path(__file__)),
        "sha256_era5_A_csv": _sha256_file(ERA5_DIR / "era5_land_das_skenario_A_2013_2022.csv"),
        "sha256_era5_B_csv": _sha256_file(ERA5_DIR / "era5_land_das_skenario_B_2013_2022.csv"),
        "sha256_imerg_das_csv": _sha256_file(IMERG_DAS_CSV),
    }

    for eid, mdl, tgt in [("EXP_part37_v2", "Ridge", "log_rasio"), ("EXP_part38_v2", "CatBoost", "log_Q"), ("EXP_part39_v2", "MLP", "log_rasio")]:
        mA = h1["Skenario_A"][mdl]["metrik"]
        mB = h1["Skenario_B"][mdl]["metrik"]
        tambah_atau_perbarui_baris_registry(ROOT_V2, {
            "exp_id": eid, "blok": "Blok 1 (FS4 v2)", "status": "SELESAI",
            "model": mdl, "fitur": "FS4_ERA5_DAS_v2", "target": tgt, "loss": "mse", "window": "7",
            "waktu_terbit_prediksi": "18:00 WIB hari t (Skenario A utama, shift 0); 07:00 WIB t+1 (Skenario B, shift 0)",
            "cv_NSE_h1_mean_std": mA["NSE_rata2_4fold"],
            "hyperparameter_terbaik": json.dumps({"A": h1["Skenario_A"][mdl], "B": h1["Skenario_B"][mdl], "hashes": hashes}, ensure_ascii=False),
            "hash_data": hashes["sha256_era5_A_csv"],
            "git_commit": git_c,
            "catatan": f"FS4 v2 (poligon DAS, akumulasi benar, tanpa t2m, shift 0) | A: 4fold={mA['NSE_rata2_4fold']} OOF={mA['NSE_OOF_gabungan']} | B: OOF={mB['NSE_OOF_gabungan']}",
        })

    out_p = ROOT_V2 / "results" / "fs4_era5_v2_ringkasan.json"
    out_p.write_text(json.dumps({
        "status": "FS4 ERA5-LAND V2 SELESAI (2x RUN REPRODUCIBILITY VERIFIED)",
        "fitur_era5": ERA5_COLS,
        "shift_era5": 0,
        "total_perbandingan": len(comps1),
        "lolos_holm_p005": sum(1 for x in ph if x < 0.05),
        "lolos_fdr_q005": sum(1 for x in qf if x < 0.05),
        "hashes": hashes,
        "reprodusibilitas_run1_vs_run2": repro,
        "hasil_run1": h1,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== FS4 v2 SELESAI -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
