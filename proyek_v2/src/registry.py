"""
Manajemen Registry (281 eksperimen wajib + 8 saran = 289 baris), env.json, dan deteksi duplikasi hash.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def _git_commit_short(cwd: Path) -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(cwd), stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return "unknown"


def simpan_env_json(root_v2: Path) -> Path:
    env_info: Dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_commit_short(root_v2.parent),
        "packages": {},
    }
    for pkg in ["numpy", "pandas", "scipy", "sklearn", "xgboost", "lightgbm", "catboost", "torch", "optuna", "shap", "pyarrow"]:
        try:
            mod = __import__(pkg)
            env_info["packages"][pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            env_info["packages"][pkg] = "MISSING"
    try:
        import torch
        env_info["cuda_available"] = bool(torch.cuda.is_available())
        env_info["device_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    except Exception:
        env_info["cuda_available"] = False

    out_p = root_v2 / "results" / "env.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(env_info, indent=2), encoding="utf-8")
    return out_p


def bangun_daftar_289_eksperimen() -> List[Dict[str, Any]]:
    """Menyusun seluruh 281 eksperimen dari perintah.md + 8 saran tambahan (EXP_part282–289)."""
    rows: List[Dict[str, Any]] = []

    def _add(idx: int, blok: str, model: str, fitur: str, target: str, loss: str, window: str, catatan: str, status: str = "BELUM"):
        rows.append({
            "exp_id": f"EXP_part{idx:02d}" if idx < 100 else f"EXP_part{idx}",
            "blok": blok,
            "status": status,
            "model": model,
            "fitur": fitur,
            "target": target,
            "loss": loss,
            "window": window,
            "waktu_terbit_prediksi": "",
            "hyperparameter_terbaik": "",
            "n_train": "",
            "n_val": "",
            "n_test": "",
            "cv_NSE_h1_mean_std": "",
            "cv_NSE_h2_mean_std": "",
            "cv_NSE_h3_mean_std": "",
            "uji_lama_NSE_h1": "",
            "uji_lama_NSE_h2": "",
            "uji_lama_NSE_h3": "",
            "uji_lama_KGE_h1": "",
            "uji_lama_RMSE_h1": "",
            "uji_lama_PBIAS_h1": "",
            "uji_lama_PI_h1": "",
            "durasi_detik": "",
            "hash_data": "",
            "hash_prediksi": "",
            "git_commit": "",
            "catatan": catatan,
        })

    # --- BLOK 0 (EXP_part01..12) ---
    b0 = [
        (1, "persistence", "F0", "level", "mse", "1", "Baseline persistence"),
        (2, "klimatologi", "F0", "level", "mse", "1", "Baseline klimatologi dari data latih"),
        (3, "ridge_e05", "F2", "level", "mse", "7", "Replikasi E05 (Ridge ARX)"),
        (4, "mlp_e37", "F2", "level", "mse", "7", "Replikasi E37 (MLP F2)"),
        (5, "lstm_l26", "F2", "log", "mse", "14", "Replikasi L26 (LSTM multi-horizon w=14)"),
        (6, "cnn_lstm_l23", "F2", "log", "mse", "14", "Replikasi L23 (CNN1D-LSTM w=14)"),
        (7, "audit_bug_duplikasi", "L07-L39", "-", "-", "7", "Audit 19 eksperimen L identik (NSE 0.7083)"),
        (8, "audit_e81_e96_p0", "A_P0", "-", "-", "7", "Audit anomali E81 & E83-E96 (NSE 0.50-0.65)"),
        (9, "audit_bootstrap_e100", "F8", "-", "-", "7", "Perbaikan bootstrap E100 sejajar tanggal"),
        (10, "audit_kebocoran", "F2_kausal", "-", "-", "7", "Uji kebocoran otomatis acak masa depan"),
        (11, "audit_huber_e29", "F2", "level/log", "huber", "7", "Audit E29 Huber LightGBM (skala delta/alpha)"),
        (12, "audit_shift_gpm", "F2", "level", "mse", "7", "Penyelarasan GPM shift -2..+2 via 4-fold CV"),
    ]
    for idx, m, f, t, l, w, c in b0:
        _add(idx, "Blok 0", m, f, t, l, w, c)

    # --- BLOK 1 (EXP_part13..42): 10 varian x 3 model = 30 ---
    varian_b1 = [
        ("a_baseline", "BELUM"),
        ("b_gpm_wib", "DITUNDA"),       # butuh unduh IMERG half-hourly V07
        ("c_gpm_2014", "DITUNDA"),      # butuh IMERG/CHIRPS 2014
        ("d_flag_lengkung", "BELUM"),
        ("e_tma_lag", "BELUM"),
        ("f_log1p_robust", "BELUM"),
        ("g_antecedent_lengkap", "BELUM"),
        ("h_musim_enso", "BELUM"),      # musim jalan, ENSO ditandai bila belum ada
        ("i_era5_soil_et", "DITUNDA"),  # butuh ERA5-Land/SMAP
        ("j_spasial_imerg", "DITUNDA"), # butuh grid IMERG mentah
    ]
    idx = 13
    for v_name, st in varian_b1:
        for mdl in ["Ridge", "LightGBM", "LSTM"]:
            _add(idx, "Blok 1", mdl, v_name, "log_rasio", "mse", "7", f"Ablasi preprocessing: {v_name}", status=st)
            idx += 1

    # --- BLOK 2 (EXP_part43..174): 22 model x 3 target x 2 set fitur = 132 ---
    models_b2 = [
        "Ridge", "ElasticNet", "SVR-RBF", "KNN", "RandomForest", "ExtraTrees",
        "XGBoost", "LightGBM", "CatBoost", "MLP", "LSTM", "GRU", "BiLSTM",
        "CNN1D-LSTM", "TCN", "Attention-LSTM", "Transformer", "TFT",
        "N-HiTS", "TiDE", "TSMixer", "PatchTST",
    ]
    for mdl in models_b2:
        for tgt in ["log_rasio", "dQ", "log_Q"]:
            for fs in ["FS1", "FS2"]:
                _add(idx, "Blok 2", mdl, fs, tgt, "mse", "7/14/30", f"Blok 2: {mdl} | {fs} | {tgt}")
                idx += 1

    # --- BLOK 3 (EXP_part175..222): 6 model terbaik x 8 varian loss/puncak = 48 ---
    varian_b3 = ["MSE", "Huber", "NSE-loss", "bobot_g0.5", "bobot_g1.0", "quantile_0.1_0.5_0.9", "CMAL_Gaussian", "multi_horizon"]
    for m_rank in range(1, 7):
        for vb in varian_b3:
            _add(idx, "Blok 3", f"TopModel_{m_rank}", "FS_best", "best", vb, "best", f"Blok 3 loss/puncak: {vb}")
            idx += 1

    # --- BLOK 4 (EXP_part223..246): 4 model x 6 skenario perluasan data = 24 ---
    sken_b4 = [
        ("1_pretrain_1918_2022", "BELUM"),
        ("2_pretrain_caravan_camels", "DITUNDA"),
        ("3_data_jam_jaman", "DITUNDA"),
        ("4_hujan_pos_bws_imerg", "DITUNDA"),
        ("5_hujan_prakiraan_arsip", "DITUNDA"),
        ("6_pos_hulu_waduk", "DITUNDA"),
    ]
    for sk, st in sken_b4:
        for m_rank in range(1, 5):
            _add(idx, "Blok 4", f"TopModel_{m_rank}", sk, "best", "mse", "best", f"Perluasan data: {sk}", status=st)
            idx += 1

    # --- BLOK 5 (EXP_part247..262): 4 hibrida x 4 model = 16 ---
    for hib in ["residual_GR4J", "residual_HBV_tank", "dekomposisi_kausal", "dua_rezim_gating"]:
        for m_rank in range(1, 5):
            _add(idx, "Blok 5", f"TopModel_{m_rank}_{hib}", "FS_best", "residual", "mse", "best", f"Hibrida: {hib}")
            idx += 1

    # --- BLOK 6 (EXP_part263..274): 12 ensemble ---
    for ens in [
        "rata_rata", "median", "bobot_invers_MSE", "stacking_Ridge", "stacking_NNLS",
        "Super_Learner", "BMA", "per_musim", "per_rezim_debit", "ensemble_seed",
        "ensemble_kuantil", "conformal_80_90",
    ]:
        _add(idx, "Blok 6", f"Ensemble_{ens}", "OOF_models", "level", "mse", "-", f"Ensemble OOF: {ens}")
        idx += 1

    # --- BLOK 7 (EXP_part275..280): 6 analisis hujan-debit ---
    b7 = [
        ("hari_biasa_resesi", "Hari biasa (<1 mm): median, P25-P75 per musim, konstanta resesi"),
        ("hari_hujan_kelas", "Hari hujan (1-5, 5-20, 20-50, >50 mm) x Q awal x API + CI 95%"),
        ("korelasi_lag_musim", "Pearson, Spearman, parsial, cross-corr lag 0-15 per musim"),
        ("analisis_banjir", "Kejadian banjir: waktu puncak, volume, koefisien limpasan"),
        ("interpretabilitas", "SHAP, PDP/ICE, permutation importance"),
        ("skenario_hujan_x", "Skenario hujan X mm saat debit Y + interval (asosiasi model)"),
    ]
    for nama_a, ket in b7:
        _add(idx, "Blok 7", f"Analisis_{nama_a}", "FS_best", "-", "-", "-", ket)
        idx += 1

    # --- BLOK 8 (EXP_part281): Final Holdout ---
    _add(idx, "Blok 8", "Top5_CV_Holdout", "FS_best", "best", "best", "best", "Evaluasi sekali di holdout baru 2023-2025 (DITUNDA bila data belum ada)", status="DITUNDA")
    idx += 1

    # --- SARAN EKSPERIMEN TAMBAHAN (EXP_part282..289) — EKSPLORATORI ---
    saran = [
        ("CatBoost_AR_Delta", "FS2", "dQ", "RMSE", "14", "EKSPLORATORI (setelah blok utama, pilih dari CV saja): CatBoost oblivious-trees pada target delta Q"),
        ("DirRec_Hybrid_MultiStep", "FS2", "log_rasio", "mse", "14", "EKSPLORATORI (setelah blok utama, pilih dari CV saja): Direct-Recursive hybrid memakai OOF Q_hat(t+1)"),
        ("MultiDecay_Storage_Bank", "FS2+", "log_rasio", "mse", "14", "EKSPLORATORI (setelah blok utama, pilih dari CV saja): Bank simpanan 4 konstanta peluruhan API (0.70/0.85/0.95/0.98)"),
        ("Ridge_SVR_LogRasio_Blend", "FS1", "log_rasio", "mse", "7", "EKSPLORATORI (setelah blok utama, pilih dari CV saja): Blend linear Ridge + SVR-RBF terkalibrasi OOF"),
        ("Light_GRN_MiniTFT", "FS2", "log_rasio", "mse", "14", "EKSPLORATORI (setelah blok utama, pilih dari CV saja): Gated Residual Network ringan tanpa attention berat"),
        ("PeakAware_NSE_Loss_NN", "FS2", "log_Q", "NSE+PeakMSE", "14", "EKSPLORATORI (setelah blok utama, pilih dari CV saja): Loss gabungan NSE + 0.3*Peak-MSE (5-seed)"),
        ("DualBranch_Level_Delta_MLP", "FS2", "dQ", "huber", "14", "EKSPLORATORI (setelah blok utama, pilih dari CV saja): MLP dua cabang baseflow (level) & stormflow (delta)"),
        ("RegimeGated_MetaStack", "OOF", "level", "mse", "-", "EKSPLORATORI (setelah blok utama, pilih dari CV saja): Stacking berbobot dinamis berdasarkan rezim hujan/resesi"),
    ]
    for m, f, t, l, w, c in saran:
        _add(idx, "Eksploratori", m, f, t, l, w, c)
        idx += 1

    return rows


def inisialisasi_proyek_v2(root_v2: Path) -> Path:
    for sub in ["results/history", "results/pred", "results/models", "results/plots", "data/processed"]:
        (root_v2 / sub).mkdir(parents=True, exist_ok=True)
    simpan_env_json(root_v2)

    reg_path = root_v2 / "results" / "registry.csv"
    if not reg_path.exists():
        df = pd.DataFrame(bangun_daftar_289_eksperimen())
        df.to_csv(reg_path, index=False)
    return reg_path


def perbarui_baris_registry(root_v2: Path, exp_id: str, updates: Dict[str, Any]) -> None:
    reg_path = root_v2 / "results" / "registry.csv"
    df = pd.read_csv(reg_path, dtype=str)
    mask = df["exp_id"] == exp_id
    if not mask.any():
        raise KeyError(f"{exp_id} tidak ditemukan di registry.csv")
    for k, v in updates.items():
        if k in df.columns:
            df.loc[mask, k] = str(v)

    # Peringatan otomatis bila ada 2 eksperimen berbeda dengan hash_prediksi identik
    h_pred = str(updates.get("hash_prediksi", "")).strip()
    if h_pred and h_pred not in {"", "nan", "None"}:
        dups = df[(df["hash_prediksi"] == h_pred) & (df["exp_id"] != exp_id)]["exp_id"].tolist()
        if dups:
            print(f"[PERINGATAN HASH DUPLIKAT] {exp_id} memiliki hash_prediksi sama dengan {dups} ({h_pred})!")

    df.to_csv(reg_path, index=False)


def tambah_atau_perbarui_baris_registry(root_v2: Path, row_dict: Dict[str, Any]) -> None:
    """Menambahkan baris baru (misal EXP_L07_re) bila belum ada, lalu memperbaruinya."""
    reg_path = root_v2 / "results" / "registry.csv"
    df = pd.read_csv(reg_path, dtype=str)
    exp_id = str(row_dict["exp_id"])
    if not (df["exp_id"] == exp_id).any():
        new_row = {col: str(row_dict.get(col, "")) for col in df.columns}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(reg_path, index=False)
    perbarui_baris_registry(root_v2, exp_id, row_dict)
