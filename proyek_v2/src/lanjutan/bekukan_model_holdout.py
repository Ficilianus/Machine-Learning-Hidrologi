"""
Pembekuan 5 Model Akhir untuk Blok 8 (Holdout Bersih 2023-2025)
===============================================================
Model terkunci (Skenario A utama & Skenario B nowcast):
  1. Persistence (Q_pred(t+1) = Q_obs(t))
  2. Ridge FS3 (log_rasio, alpha=50.0)
  3. MLP FS2 (log_rasio, 5 seed [42, 123, 2024, 777, 999])
  4. CatBoost FS2 (log_Q, iterations=350, depth=6, lr=0.03)
  5. Ensemble NNLS (bobot non-negatif dari OOF 4-fold [Ridge FS3, CatBoost FS2, MLP FS2] + Conformal 80/90%)

Menyimpan konfigurasi, bobot, skrip, salinan OOF CV, hash SHA-256 data/bobot/skrip/prediksi
ke `proyek_v2/results/beku_holdout/`. TIDAK menjalankan evaluasi baru.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from catboost import CatBoostRegressor
from scipy.optimize import nnls
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT_V2 = Path(__file__).resolve().parent.parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok2_kompetisi import SEEDS_5, TCOLS, _decode_target, _encode_target, _split_inner_kronologis, bangun_fitur_fs
from src.langkah2_3_blok1_das import IMERG_DAS_CSV, muat_data_dengan_hujan_das
from src.models_blok2 import DEVICE, _MLPNet, latih_neural_gpu

BEKU_DIR = ROOT_V2 / "results" / "beku_holdout"
BOBOT_DIR = BEKU_DIR / "bobot"
OOF_DIR = BEKU_DIR / "oof_cv"
SCR_DIR = BEKU_DIR / "scripts"
for d in (BEKU_DIR, BOBOT_DIR, OOF_DIR, SCR_DIR):
    d.mkdir(parents=True, exist_ok=True)

PRED_OLD = ROOT_V2 / "results" / "pred"
PRED_LAN = ROOT_V2 / "results" / "lanjutan" / "pred"
DATA_DIR = Path(r"D:\7. Machine Learning Hidrologi\dataset")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 1. Salin konfigurasi & skrip inti
    shutil.copy2(ROOT_V2 / "config.yaml", BEKU_DIR / "config_beku.yaml")
    core_scripts = [
        ROOT_V2 / "src" / "data_pipeline.py",
        ROOT_V2 / "src" / "metrics.py",
        ROOT_V2 / "src" / "blok2_kompetisi.py",
        ROOT_V2 / "src" / "models_blok2.py",
        ROOT_V2 / "src" / "langkah2_3_blok1_das.py",
        Path(__file__),
    ]
    for sp in core_scripts:
        shutil.copy2(sp, SCR_DIR / sp.name)

    manifest: Dict[str, Any] = {
        "dibekukan_pada": datetime.now().strftime("%Y-%m-%d %H:%M:%S WIB"),
        "tujuan": "Blok 8 Holdout Bersih 2023-2025 (dijalankan SEKALI setelah data PDA 2023-2025 tersedia)",
        "model_terkunci_5": ["Persistence", "Ridge_FS3", "MLP_FS2_5seed", "CatBoost_FS2", "Ensemble_NNLS"],
        "skenario": {
            "A": "Prakiraan murni, terbit 18:00 WIB hari t (hujan 18:00 WIB t-1 s.d. 18:00 WIB t)",
            "B": "Nowcast, terbit 07:00 WIB hari t+1 (hujan 07:00 WIB t s.d. 07:00 WIB t+1; 1/3 target Q_07(t+1) teramati saat terbit)",
        },
        "fitur_terkunci": {},
        "bobot_ensemble_nnls": {},
        "hash_sha256_data": {},
        "hash_sha256_bobot": {},
        "hash_sha256_skrip": {},
        "hash_sha256_prediksi_oof_cv": {},
    }

    # 2. Fit & simpan bobot final (data latih 2013 & 2015-2022 <= 2022-12-28) untuk A & B
    df_h_a = muat_data_dengan_hujan_das(cfg, "A", include_pda_2014=False)
    q_map = dict(zip(pd.to_datetime(df_h_a["tanggal"]), df_h_a["debit_target"]))

    for sk in ("A", "B"):
        df_h = muat_data_dengan_hujan_das(cfg, sk, include_pda_2014=False)
        df_fs2, feats_fs2 = bangun_fitur_fs(df_h, "FS2", jendela=7)
        df_fs3, feats_fs3 = bangun_fitur_fs(df_h, "FS3", jendela=7)
        manifest["fitur_terkunci"]["FS2"] = feats_fs2
        manifest["fitur_terkunci"]["FS3"] = feats_fs3

        # (a) Ridge FS3 (log_rasio, alpha=50.0)
        X3 = df_fs3[feats_fs3].to_numpy(dtype=np.float32)
        q3 = df_fs3["debit_t"].to_numpy()
        y3 = _encode_target(df_fs3[TCOLS].to_numpy(), q3, "log_rasio")
        sc3 = StandardScaler()
        mdl_ridge = Ridge(alpha=50.0).fit(sc3.fit_transform(X3), y3)
        p_ridge = BOBOT_DIR / f"ridge_fs3_{sk}.joblib"
        joblib.dump({"scaler": sc3, "model": mdl_ridge, "features": feats_fs3, "target": "log_rasio"}, p_ridge)

        # (b) CatBoost FS2 (log_Q, h=1..3 -> simpan h=1 utama)
        X2 = df_fs2[feats_fs2].to_numpy(dtype=np.float32)
        q2 = df_fs2["debit_t"].to_numpy()
        y2_lq = _encode_target(df_fs2[TCOLS].to_numpy(), q2, "log_Q")[:, 0]
        mdl_cb = CatBoostRegressor(iterations=350, depth=6, learning_rate=0.03, random_seed=42, thread_count=-1, verbose=0, allow_writing_files=False).fit(X2, y2_lq)
        p_cb = BOBOT_DIR / f"catboost_fs2_{sk}.cbm"
        mdl_cb.save_model(str(p_cb))

        # (c) MLP FS2 (5 seed, log_rasio)
        y2_lr = _encode_target(df_fs2[TCOLS].to_numpy(), q2, "log_rasio")
        i1, i2 = _split_inner_kronologis(len(df_fs2), gap=3, frac_train=0.85)
        sc2 = StandardScaler()
        X2_1s, X2_2s = sc2.fit_transform(X2[i1]), sc2.transform(X2[i2])
        p_mlp_sc = BOBOT_DIR / f"mlp_fs2_{sk}_scaler.joblib"
        joblib.dump({"scaler": sc2, "features": feats_fs2, "target": "log_rasio", "hidden": 48, "dropout": 0.15, "seeds": SEEDS_5}, p_mlp_sc)
        for s in SEEDS_5:
            net, _ = latih_neural_gpu(_MLPNet(X2.shape[1], 48, 0.15, 3), X2_1s, y2_lr[i1], X2_2s, y2_lr[i2], lr=1e-3, seed=s, max_epochs=50, patience=9)
            torch.save(net.state_dict(), BOBOT_DIR / f"mlp_fs2_{sk}_s{s}.pt")

        # (d) Salin OOF CV 4-fold + hitung bobot NNLS & kuantil Conformal 80/90% dari OOF CV
        oof_r = pd.read_parquet(PRED_OLD / f"EXP_part_FS3_01_oof_{sk}.parquet")[["tanggal", "obs_h1", "pred_h1"]]
        oof_c = pd.read_parquet(PRED_OLD / f"EXP_part96_oof_{sk}.parquet")[["tanggal", "obs_h1", "pred_h1"]]
        oof_m = pd.read_parquet(PRED_OLD / f"EXP_part98_oof_{sk}.parquet")[["tanggal", "obs_h1", "pred_h1"]]
        oof_e = pd.read_parquet(PRED_LAN / f"EXP_part300_EnsBesar_NNLS_oof_{sk}.parquet")[["tanggal", "obs_h1", "pred_h1"]]

        oof_p = oof_m[["tanggal", "obs_h1"]].copy()
        oof_p["pred_h1"] = pd.to_datetime(oof_p["tanggal"]).map(q_map).astype(float)

        oof_p.to_parquet(OOF_DIR / f"Persistence_oof_{sk}.parquet", index=False)
        oof_r.to_parquet(OOF_DIR / f"Ridge_FS3_oof_{sk}.parquet", index=False)
        oof_c.to_parquet(OOF_DIR / f"CatBoost_FS2_oof_{sk}.parquet", index=False)
        oof_m.to_parquet(OOF_DIR / f"MLP_FS2_oof_{sk}.parquet", index=False)
        oof_e.to_parquet(OOF_DIR / f"Ensemble_NNLS_oof_{sk}.parquet", index=False)

        # Fit bobot NNLS beku pada 3 model inti [Ridge_FS3, CatBoost_FS2, MLP_FS2] untuk inferensi mandiri holdout
        mm = oof_r.rename(columns={"pred_h1": "Ridge_FS3"}).merge(
            oof_c[["tanggal", "pred_h1"]].rename(columns={"pred_h1": "CatBoost_FS2"}), on="tanggal"
        ).merge(
            oof_m[["tanggal", "pred_h1"]].rename(columns={"pred_h1": "MLP_FS2"}), on="tanggal"
        )
        P_mat = mm[["Ridge_FS3", "CatBoost_FS2", "MLP_FS2"]].to_numpy(dtype=np.float64)
        y_vec = mm["obs_h1"].to_numpy(dtype=np.float64)
        w, _ = nnls(P_mat, y_vec)
        w_norm = (w / np.sum(w)).tolist()
        res_abs = np.abs(y_vec - (P_mat @ (w / np.sum(w))))
        ens_info = {
            "anggota": ["Ridge_FS3", "CatBoost_FS2", "MLP_FS2"],
            "bobot_nnls_normalisasi": {k: round(float(v), 6) for k, v in zip(["Ridge_FS3", "CatBoost_FS2", "MLP_FS2"], w_norm)},
            "conformal_q80_m3s": round(float(np.quantile(res_abs, 0.80)), 4),
            "conformal_q90_m3s": round(float(np.quantile(res_abs, 0.90)), 4),
        }
        (BOBOT_DIR / f"ensemble_nnls_bobot_{sk}.json").write_text(json.dumps(ens_info, indent=2), encoding="utf-8")
        manifest["bobot_ensemble_nnls"][sk] = ens_info
        print(f"[BEKU | {sk}] Selesai | NNLS={ens_info['bobot_nnls_normalisasi']} | q80={ens_info['conformal_q80_m3s']} | q90={ens_info['conformal_q90_m3s']}", flush=True)

    # 3. Hitung SHA-256 semua data, bobot, skrip, & OOF CV
    data_files = {
        "merged_MA_PUBDEB_GPM_clean.csv": DATA_DIR / "dataset debit n curah hujan" / "merged_MA_PUBDEB_GPM_clean.csv",
        "debit_citarum_nanjung.csv": DATA_DIR / "dataset debit n curah hujan" / "debit_citarum_nanjung.csv",
        "imerg_v07_final_AB_2013_2022_das.csv": IMERG_DAS_CSV,
        "era5_land_das_skenario_A_2013_2022.csv": DATA_DIR / "geospasial" / "era5_land" / "era5_land_das_skenario_A_2013_2022.csv",
        "era5_land_das_skenario_B_2013_2022.csv": DATA_DIR / "geospasial" / "era5_land" / "era5_land_das_skenario_B_2013_2022.csv",
        "das_citarum_nanjung_srtm30m.geojson": DATA_DIR / "geospasial" / "das_citarum_nanjung_srtm30m.geojson",
    }
    for k, p in data_files.items():
        if p.exists():
            manifest["hash_sha256_data"][k] = sha256_file(p)
    for p in sorted(BOBOT_DIR.glob("*")):
        manifest["hash_sha256_bobot"][p.name] = sha256_file(p)
    for p in sorted(SCR_DIR.glob("*")):
        manifest["hash_sha256_skrip"][p.name] = sha256_file(p)
    for p in sorted(OOF_DIR.glob("*.parquet")):
        manifest["hash_sha256_prediksi_oof_cv"][p.name] = sha256_file(p)
    manifest["hash_sha256_config"] = sha256_file(BEKU_DIR / "config_beku.yaml")

    (BEKU_DIR / "manifest_beku.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== PEMBEKUAN SELESAI -> {BEKU_DIR / 'manifest_beku.json'} ===", flush=True)


if __name__ == "__main__":
    main()
