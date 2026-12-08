"""
Skrip orkestrasi eksperimen prediksi debit harian Citarum–Nanjung.

Penggunaan:
- Cek daftar eksperimen tanpa melatih:
    python -m src.run_experiments --dry-run
- Jalankan seluruh eksperimen:
    python -m src.run_experiments
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler

from src.data_loader import (
    bagi_kronologis_dengan_gap,
    buat_lipatan_expanding_cv,
    muat_eksperimen,
    muat_konfigurasi,
    proses_dan_simpan_data,
)
from src.evaluate import buat_grafik_diagnostik, evaluasi_lengkap
from src.features import bangun_fitur_dan_target
from src.models import (
    ModelKlimatologi,
    ModelPersistence,
    PembungkusNeural,
    atur_seed,
    buat_model_tabular,
)

MODEL_NEURAL = {"mlp", "gru", "lstm", "tcn"}


def estimasi_waktu_detik(daftar_exp: List[Dict[str, Any]], jumlah_seed_neural: int) -> float:
    """Memberikan perkiraan kasar waktu eksekusi (detik) untuk CPU laptop standar."""
    perkiraan = {
        "persistence": 0.2,
        "klimatologi": 0.2,
        "ridge": 0.5,
        "random_forest": 4.0,
        "xgboost": 6.0,
        "lightgbm": 4.0,
        "mlp": 10.0 * jumlah_seed_neural,
        "gru": 18.0 * jumlah_seed_neural,
        "lstm": 20.0 * jumlah_seed_neural,
        "tcn": 15.0 * jumlah_seed_neural,
    }
    return sum(perkiraan.get(e["model"], 5.0) for e in daftar_exp)


def cetak_dry_run(daftar_exp: List[Dict[str, Any]], cfg: Dict[str, Any]) -> None:
    """Mencetak ringkasan eksperimen tanpa melakukan pelatihan apa pun."""
    seeds_neural = cfg.get("seeds_neural", [42, 123, 2024])
    print("=" * 95)
    print(f"DRY RUN: Ditemukan {len(daftar_exp)} eksperimen di experiments.yaml (TANPA TRAINING)")
    print("=" * 95)
    print(f"{'ID':<5} | {'Jalur':<5} | {'Model':<14} | {'Fitur':<5} | {'Jendela':<7} | {'Transform':<9} | {'Loss':<12}")
    print("-" * 95)
    total_run = 0
    for e in daftar_exp:
        n_seed = len(seeds_neural) if e["model"] in MODEL_NEURAL else 1
        total_run += n_seed
        print(
            f"{e['id']:<5} | {e['jalur']:<5} | {e['model']:<14} | "
            f"{e['set_fitur']:<5} | {e['jendela']:<7} | {e['target_transform']:<9} | {e['loss']:<12}"
        )
    est_s = estimasi_waktu_detik(daftar_exp, len(seeds_neural))
    print("-" * 95)
    print(f"Total eksperimen unik : {len(daftar_exp)}")
    print(f"Total eksekusi training (termasuk multi-seed neural {len(seeds_neural)}x): {total_run}")
    print(f"Perkiraan waktu jalan (CPU standar): ~{est_s / 60:.1f} menit ({est_s:.0f} detik)")
    print("=" * 95)


def jalankan_satu_eksperimen(
    exp: Dict[str, Any],
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    cfg: Dict[str, Any],
    root: Path,
) -> Dict[str, Any]:
    """Menjalankan satu eksperimen penuh (latih, validasi, expanding CV, dan evaluasi uji)."""
    t0 = time.time()
    exp_id = exp["id"]
    jalur = exp["jalur"]
    nama_model = exp["model"]
    set_fitur = exp["set_fitur"]
    jendela = int(exp["jendela"])
    target_tf = exp.get("target_transform", "asli")
    loss_name = exp.get("loss", "mse")
    params = exp.get("params", {}) or {}
    api_k = exp.get("api_decay_k", None)

    df_src = df_a if jalur.upper() == "A" else df_b
    df_fitur, daftar_fitur, daftar_target = bangun_fitur_dan_target(
        df_src, set_fitur=set_fitur, jendela=jendela, cfg=cfg, api_decay_k=api_k, jalur=jalur
    )

    p_cfg = cfg["pembagian_data"]
    gap_hari = int(p_cfg["gap_hari"] if p_cfg["gap_hari"] is not None else max(jendela, 30))
    df_tr, df_va, df_te = bagi_kronologis_dengan_gap(
        df_fitur,
        rasio_latih=float(p_cfg["rasio_latih"]),
        rasio_validasi=float(p_cfg["rasio_validasi"]),
        gap_baris=gap_hari,
    )

    # Ambang debit tinggi dihitung HANYA dari data latih
    q_tr_all = df_tr["debit_t"].to_numpy()
    p90_latih = float(np.percentile(q_tr_all, 90))
    p95_latih = float(np.percentile(q_tr_all, 95))

    X_tr, y_tr_raw = df_tr[daftar_fitur].to_numpy(), df_tr[daftar_target].to_numpy()
    X_va, y_va_raw = df_va[daftar_fitur].to_numpy(), df_va[daftar_target].to_numpy()
    X_te, y_te_raw = df_te[daftar_fitur].to_numpy(), df_te[daftar_target].to_numpy()

    def _transform_y(y: np.ndarray) -> np.ndarray:
        return np.log1p(y) if target_tf == "log" else y

    def _inv_y(y: np.ndarray) -> np.ndarray:
        return np.maximum(np.expm1(y), 0.0) if target_tf == "log" else np.maximum(y, 0.0)

    y_tr = _transform_y(y_tr_raw)
    y_va = _transform_y(y_va_raw)

    horizon_list = [int(h) for h in cfg["fitur"]["horizon"]]
    folder_models = root / cfg["paths"]["folder_models"]
    folder_models.mkdir(parents=True, exist_ok=True)

    kepentingan = None
    nse_h1_seeds: List[float] = []

    if nama_model == "persistence":
        mdl = ModelPersistence().fit(X_tr, y_tr)
        y_pred_te = mdl.predict(X_te, df_te["debit_t"].to_numpy(), len(horizon_list))
    elif nama_model == "klimatologi":
        mdl = ModelKlimatologi().fit(df_tr["tanggal"], y_tr_raw)
        y_pred_te = mdl.predict(df_te["tanggal"])
    elif nama_model in MODEL_NEURAL:
        seeds = cfg.get("seeds_neural", [42, 123, 2024])
        preds = []
        for s in seeds:
            mdl_n = PembungkusNeural(nama_model, params, loss_name, cfg["pelatihan_neural"], seed=int(s))
            mdl_n.fit(X_tr, y_tr, X_va, y_va)
            p_te = _inv_y(mdl_n.predict(X_te))
            preds.append(p_te)
            # Catat NSE h+1 per seed
            ss_res = np.sum((y_te_raw[:, 0] - p_te[:, 0]) ** 2)
            ss_tot = np.sum((y_te_raw[:, 0] - np.mean(y_te_raw[:, 0])) ** 2)
            nse_h1_seeds.append(float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"))
        y_pred_te = np.mean(preds, axis=0)
    else:
        seed = int(cfg.get("seed_utama", 42))
        atur_seed(seed)
        scaler = StandardScaler()
        if nama_model == "ridge":
            X_tr_in = scaler.fit_transform(X_tr)
            X_te_in = scaler.transform(X_te)
        else:
            X_tr_in, X_te_in = X_tr, X_te

        mdl = buat_model_tabular(nama_model, params, loss_name, seed=seed)
        mdl.fit(X_tr_in, y_tr)
        y_pred_te = _inv_y(mdl.predict(X_te_in))

        # Simpan model & metadata untuk skenario jika hujan
        joblib.dump(
            {"model": mdl, "scaler": scaler if nama_model == "ridge" else None, "fitur": daftar_fitur, "exp": exp},
            folder_models / f"{exp_id}.joblib",
        )

        # Hitung feature importance (untuk model pohon)
        if nama_model == "random_forest" and hasattr(mdl, "feature_importances_"):
            kepentingan = mdl.feature_importances_
        elif hasattr(mdl, "estimators_") and len(mdl.estimators_) > 0 and hasattr(mdl.estimators_[0], "feature_importances_"):
            kepentingan = mdl.estimators_[0].feature_importances_
        elif nama_model == "ridge":
            perm = permutation_importance(mdl, X_te_in, y_te_raw if target_tf == "asli" else _transform_y(y_te_raw), n_repeats=5, random_state=seed)
            kepentingan = perm.importances_mean

    # Evaluasi pada himpunan uji
    metrik = evaluasi_lengkap(
        tanggal=df_te["tanggal"],
        q_t=df_te["debit_t"].to_numpy(),
        hujan_t=df_te["hujan_t"].to_numpy(),
        y_obs=y_te_raw,
        y_pred=y_pred_te,
        horizon_list=horizon_list,
        ambang_naik=float(cfg["target"]["ambang_naik_relatif"]),
        ambang_hujan_mm=float(cfg["fitur"]["ambang_hari_hujan_mm"]),
        ambang_p90=p90_latih,
        ambang_p95=p95_latih,
    )

    # Expanding-window CV sederhana pada latih+validasi (khusus model tabular cepat)
    cv_nse_h1 = float("nan")
    if nama_model in {"ridge", "random_forest", "xgboost", "lightgbm"}:
        df_tv = pd.concat([df_tr, df_va], ignore_index=True)
        folds = buat_lipatan_expanding_cv(df_tv, int(p_cfg["cv_expanding_folds"]), gap_hari)
        fold_scores = []
        for f_tr, f_va in folds:
            m_cv = buat_model_tabular(nama_model, params, loss_name, int(cfg.get("seed_utama", 42)))
            sc_cv = StandardScaler()
            Xf_tr = sc_cv.fit_transform(f_tr[daftar_fitur].to_numpy()) if nama_model == "ridge" else f_tr[daftar_fitur].to_numpy()
            Xf_va = sc_cv.transform(f_va[daftar_fitur].to_numpy()) if nama_model == "ridge" else f_va[daftar_fitur].to_numpy()
            m_cv.fit(Xf_tr, _transform_y(f_tr[daftar_target].to_numpy()))
            p_cv = _inv_y(m_cv.predict(Xf_va))
            obs_cv = f_va[daftar_target[0]].to_numpy()
            denom = np.sum((obs_cv - np.mean(obs_cv)) ** 2)
            if denom > 0:
                fold_scores.append(float(1.0 - np.sum((obs_cv - p_cv[:, 0]) ** 2) / denom))
        if fold_scores:
            cv_nse_h1 = float(np.mean(fold_scores))

    # Buat grafik diagnostik
    buat_grafik_diagnostik(
        exp_id=exp_id,
        tanggal=df_te["tanggal"],
        y_obs=y_te_raw,
        y_pred=y_pred_te,
        folder_plots=root / cfg["paths"]["folder_plots"],
        nama_fitur=daftar_fitur,
        kepentingan_fitur=kepentingan,
    )

    baris = {
        "id": exp_id,
        "jalur": jalur,
        "model": nama_model,
        "set_fitur": set_fitur,
        "jendela": jendela,
        "target_transform": target_tf,
        "loss": loss_name,
        "n_latih": len(df_tr),
        "n_validasi": len(df_va),
        "n_uji": len(df_te),
        "cv_NSE_h1": cv_nse_h1,
        "neural_NSE_h1_std": float(np.std(nse_h1_seeds)) if nse_h1_seeds else float("nan"),
        "durasi_detik": round(time.time() - t0, 2),
    }
    baris.update(metrik)
    return baris


def main() -> None:
    parser = argparse.ArgumentParser(description="Orkestrasi eksperimen prediksi debit Citarum-Nanjung.")
    parser.add_argument("--config", default="config.yaml", help="Path ke config.yaml")
    parser.add_argument("--experiments", default="experiments.yaml", help="Path ke experiments.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Hanya cetak daftar eksperimen tanpa training")
    args = parser.parse_args()

    cfg = muat_konfigurasi(args.config)
    daftar_exp = muat_eksperimen(args.experiments)

    if args.dry_run:
        cetak_dry_run(daftar_exp, cfg)
        return

    root = Path(".")
    df_a, df_b = proses_dan_simpan_data(cfg, root_proyek=root)

    out_csv = root / cfg["paths"]["file_hasil_eksperimen"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    semua_hasil: List[Dict[str, Any]] = []
    for idx, exp in enumerate(daftar_exp, start=1):
        print(f"[{idx}/{len(daftar_exp)}] Menjalankan {exp['id']} ({exp['model']} | {exp['set_fitur']} | w={exp['jendela']})...")
        res = jalankan_satu_eksperimen(exp, df_a, df_b, cfg, root)
        semua_hasil.append(res)
        # Simpan inkremental per eksperimen agar hasil tidak hilang bila proses terhenti
        pd.DataFrame(semua_hasil).to_csv(out_csv, index=False)
        print(f"    -> Selesai dalam {res['durasi_detik']}s | NSE_h1={res.get('NSE_h1', float('nan')):.4f} | RMSE_h1={res.get('RMSE_h1', float('nan')):.2f}")

    print(f"\nSeluruh hasil eksperimen disimpan ke: {out_csv}")


if __name__ == "__main__":
    main()
