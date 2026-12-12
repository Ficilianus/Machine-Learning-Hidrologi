"""
Skrip orkestrasi eksperimen prediksi debit harian Citarum–Nanjung (E01–E80).

Penggunaan:
- Cek daftar eksperimen tanpa melatih:
    python src/run_experiments.py --dry-run
    python src/run_experiments.py --dry-run --prioritas 1
- Jalankan seluruh eksperimen (otomatis resume):
    python src/run_experiments.py
- Jalankan hanya prioritas 1 atau 2:
    python src/run_experiments.py --prioritas 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROYEK_ROOT = Path(__file__).resolve().parent.parent
if str(PROYEK_ROOT) not in sys.path:
    sys.path.insert(0, str(PROYEK_ROOT))

import joblib
import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from sklearn.linear_model import ElasticNetCV, Ridge, RidgeCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from src.data_loader import (
    bagi_kronologis_dengan_gap,
    bagi_tanggal_tetap,
    bangun_jalur_a_p0,
    buat_lipatan_expanding_cv,
    buat_rolling_origin_tahunan,
    hitung_dan_simpan_klimatologi_p3,
    muat_eksperimen,
    muat_konfigurasi,
    proses_dan_simpan_data,
)
from src.evaluate import (
    block_bootstrap_nse,
    buat_grafik_diagnostik,
    evaluasi_bersyarat_dan_musim,
    evaluasi_lengkap,
    hitung_nse,
    hitung_pod_far_csi,
    hitung_skill_score,
)
from src.features import bangun_fitur_dan_target
from src.models import (
    ModelKlimatologi,
    ModelPersistence,
    PembungkusNeural,
    atur_seed,
    buat_model_tabular,
    kalibrasi_bias_isotonik,
    latih_klasifikator_naik,
)

MODEL_NEURAL = {"mlp", "gru", "lstm", "tcn"}


def _transform_target(
    y_raw: np.ndarray,
    q_t: np.ndarray,
    tf: str,
    df_ref: Optional[pd.DataFrame] = None,
    horizon_list: Optional[List[int]] = None,
) -> np.ndarray:
    if tf == "log":
        return np.log1p(np.maximum(y_raw, 0.0))
    if tf == "dQ":
        return y_raw - q_t.reshape(-1, 1)
    if tf == "log_rasio":
        return np.log(np.maximum(y_raw, 1e-6) / np.maximum(q_t.reshape(-1, 1), 1e-6))
    if tf == "z_selisih" and df_ref is not None and horizon_list is not None:
        z_t = df_ref["z_t"].to_numpy().reshape(-1, 1)
        z_fut = np.column_stack([
            (np.log(np.maximum(y_raw[:, i], 1e-6)) - df_ref[f"mu_lq_t+{h}"].to_numpy()) / df_ref[f"sd_lq_t+{h}"].to_numpy()
            for i, h in enumerate(horizon_list)
        ])
        return z_fut - z_t
    return y_raw


def _inverse_target(
    y_pred: np.ndarray,
    q_t: np.ndarray,
    tf: str,
    df_ref: Optional[pd.DataFrame] = None,
    horizon_list: Optional[List[int]] = None,
) -> np.ndarray:
    if tf == "log":
        return np.maximum(np.expm1(y_pred), 0.0)
    if tf == "dQ":
        return np.maximum(q_t.reshape(-1, 1) + y_pred, 0.0)
    if tf == "log_rasio":
        return np.maximum(q_t.reshape(-1, 1) * np.exp(np.clip(y_pred, -10.0, 10.0)), 0.0)
    if tf == "z_selisih" and df_ref is not None and horizon_list is not None:
        z_t = df_ref["z_t"].to_numpy().reshape(-1, 1)
        z_hat = z_t + y_pred
        return np.column_stack([
            np.exp(np.clip(df_ref[f"mu_lq_t+{h}"].to_numpy() + z_hat[:, i] * df_ref[f"sd_lq_t+{h}"].to_numpy(), -5.0, 10.0))
            for i, h in enumerate(horizon_list)
        ])
    return np.maximum(y_pred, 0.0)


def _hitung_bobot_sampel(q_tr: np.ndarray, gamma: Optional[float]) -> Optional[np.ndarray]:
    if gamma is None or float(gamma) == 0.0:
        return None
    med = float(np.median(q_tr))
    return np.power(np.maximum(q_tr, 1e-6) / max(med, 1e-6), float(gamma))


def estimasi_waktu_rentang(daftar_exp: List[Dict[str, Any]], default_seeds: int) -> Tuple[float, float]:
    """Mengembalikan estimasi rentang waktu jalan (min_detik, max_detik) pada CPU standar."""
    perkiraan = {
        "persistence": (0.2, 0.8),
        "klimatologi": (0.2, 0.8),
        "ridge": (0.4, 1.5),
        "random_forest": (2.5, 7.0),
        "xgboost": (3.0, 12.0),
        "lightgbm": (2.0, 8.0),
        "mlp": (6.0, 18.0),
        "gru": (10.0, 28.0),
        "lstm": (12.0, 32.0),
        "tcn": (10.0, 25.0),
        "linear_cv": (3.0, 10.0),
        "mlp_grid": (60.0, 180.0),
        "mlp_reg_grid": (45.0, 130.0),
        "mlp_best": (8.0, 22.0),
        "mlp_weight_grid": (25.0, 75.0),
        "ensemble_avg": (0.3, 1.0),
        "ensemble_stack": (0.5, 2.0),
        "bias_isotonic": (0.3, 1.0),
        "xgboost_rs": (90.0, 260.0),
        "huber_fixed": (15.0, 45.0),
        "jalurb_eval_a": (8.0, 25.0),
        "f7_combo": (15.0, 45.0),
        "oracle_xgb_mlp": (20.0, 60.0),
        "oracle_noisy": (15.0, 45.0),
        "cls_naik_langsung": (4.0, 15.0),
        "oof_high_flow": (15.0, 45.0),
        "eval_bootstrap": (2.0, 8.0),
        "eval_kondisional": (0.5, 2.0),
        "baseline_p0_combo": (15.0, 45.0),
        "ridge_gpm_shift": (2.0, 6.0),
        "mlp_f8_grid": (80.0, 220.0),
        "xgboost_ro_rs": (120.0, 320.0),
        "hurdle_dua_rezim": (8.0, 22.0),
        "residual_boosting": (5.0, 15.0),
        "ensemble_ro_cv": (15.0, 45.0),
        "mlp_multitugas": (15.0, 45.0),
        "gru_pretrain_finetune": (40.0, 110.0),
        "model_musiman_terpisah": (2.0, 6.0),
        "mlp_bobot_puncak_pbias": (25.0, 75.0),
        "refit_top3_uji": (15.0, 45.0),
        "rolling_origin_5fold": (30.0, 90.0),
        "probabilistik_kuantil": (10.0, 30.0),
        "oof_high_flow_p0": (15.0, 45.0),
        "eval_bootstrap_p0": (2.0, 8.0),
        "conditional_imerg_chirps": (0.2, 0.5),
        "conditional_bws_thiessen": (0.2, 0.5),
    }
    t_min, t_max = 0.0, 0.0
    for e in daftar_exp:
        lo, hi = perkiraan.get(e["model"], (4.0, 15.0))
        if e["model"] in MODEL_NEURAL or e["model"] == "mlp_best":
            ns = int(e.get("n_seeds", default_seeds))
            lo *= ns
            hi *= ns
        t_min += lo
        t_max += hi
    return t_min, t_max


def cetak_dry_run(daftar_exp: List[Dict[str, Any]], cfg: Dict[str, Any], prioritas: Optional[int] = None) -> None:
    """Mencetak ringkasan eksperimen tanpa melakukan pelatihan apa pun."""
    seeds_neural = cfg.get("seeds_neural", [42, 123, 2024])
    label_p = f"PRIORITAS {prioritas}" if prioritas is not None else "SEMUA"
    print("=" * 105)
    print(f"DRY RUN ({label_p}): Ditemukan {len(daftar_exp)} eksperimen (TANPA TRAINING)")
    print("=" * 105)
    print(f"{'ID':<5} | {'P':<2} | {'Jalur':<6} | {'Model':<18} | {'Fitur':<7} | {'Jendela':<7} | {'Transform':<9} | {'Loss':<12}")
    print("-" * 105)
    total_run = 0
    for e in daftar_exp:
        ns = int(e.get("n_seeds", len(seeds_neural))) if (e["model"] in MODEL_NEURAL or e["model"] == "mlp_best") else 1
        total_run += ns
        p_str = str(e.get("prioritas", "-"))
        print(
            f"{e['id']:<5} | {p_str:<2} | {e['jalur']:<6} | {e['model']:<18} | "
            f"{e['set_fitur']:<7} | {e['jendela']:<7} | {e.get('target_transform','asli'):<9} | {e.get('loss','mse'):<12}"
        )
    t_min, t_max = estimasi_waktu_rentang(daftar_exp, len(seeds_neural))
    print("-" * 105)
    print(f"Total eksperimen unik : {len(daftar_exp)} | Total training run (termasuk multi-seed): {total_run}")
    print(f"ESTIMASI waktu jalan (bukan hasil pengukuran, CPU standar): {t_min/60:.1f} – {t_max/60:.1f} menit")
    print("=" * 105)


def _simpan_hasil_csv_dan_xlsx(semua_hasil: List[Dict[str, Any]], out_csv: Path, out_xlsx: Path) -> None:
    """Menyimpan hasil ke CSV dan memperbarui sheet Hasil_Eksperimen pada XLSX tanpa menghapus sheet Penjelasan_Kolom."""
    df_out = pd.DataFrame(semua_hasil)
    df_out.to_csv(out_csv, index=False)

    if out_xlsx.exists():
        wb = openpyxl.load_workbook(out_xlsx)
        if "Hasil_Eksperimen" in wb.sheetnames:
            idx_s = wb.sheetnames.index("Hasil_Eksperimen")
            del wb["Hasil_Eksperimen"]
            ws = wb.create_sheet(title="Hasil_Eksperimen", index=idx_s)
        else:
            ws = wb.create_sheet(title="Hasil_Eksperimen", index=0)
    else:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Hasil_Eksperimen"

    thin = Side(border_style="thin", color="D9D9D9")
    border_cell = Border(left=thin, right=thin, top=thin, bottom=thin)
    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10)

    for c_idx, col_name in enumerate(df_out.columns, start=1):
        c = ws.cell(row=1, column=c_idx, value=str(col_name))
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border_cell

    for r_idx, row in enumerate(df_out.itertuples(index=False), start=2):
        for c_idx, val in enumerate(row, start=1):
            clean_v = None if pd.isna(val) else val
            c = ws.cell(row=r_idx, column=c_idx, value=clean_v)
            c.font = body_font
            c.border = border_cell

    for c_idx, col_name in enumerate(df_out.columns, start=1):
        ws.column_dimensions[get_column_letter(c_idx)].width = min(max(len(str(col_name)) + 3, 12), 34)
    ws.freeze_panes = "B2"
    wb.save(out_xlsx)


def _siapkan_split_jalur_a(
    df_a: pd.DataFrame,
    set_fitur: str,
    jendela: int,
    cfg: Dict[str, Any],
    api_k: Optional[float] = None,
    oracle_sigma: Optional[float] = None,
    pakai_p0: bool = False,
    df_klim: Optional[pd.DataFrame] = None,
    gpm_shift: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], List[str], float, float]:
    df_fitur, daftar_fitur, daftar_target = bangun_fitur_dan_target(
        df_a, set_fitur=set_fitur, jendela=jendela, cfg=cfg, api_decay_k=api_k,
        jalur="A_P0" if pakai_p0 else "A", oracle_sigma=oracle_sigma,
        df_klim=df_klim, gpm_shift=gpm_shift,
    )
    if pakai_p0:
        df_tr, df_va, df_te = bagi_tanggal_tetap(df_fitur, cfg)
    else:
        p_cfg = cfg["pembagian_data"]
        gap_hari = int(p_cfg["gap_hari"] if p_cfg["gap_hari"] is not None else max(jendela, 30))
        df_tr, df_va, df_te = bagi_kronologis_dengan_gap(
            df_fitur,
            rasio_latih=float(p_cfg["rasio_latih"]),
            rasio_validasi=float(p_cfg["rasio_validasi"]),
            gap_baris=gap_hari,
        )
    q_tr_all = df_tr["debit_t"].to_numpy()
    return df_tr, df_va, df_te, daftar_fitur, daftar_target, float(np.percentile(q_tr_all, 90)), float(np.percentile(q_tr_all, 95))


def _evaluasi_dan_simpan_pred(
    exp: Dict[str, Any],
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    df_te: pd.DataFrame,
    y_pred_va: Optional[np.ndarray],
    y_pred_te: np.ndarray,
    p90: float,
    p95: float,
    cfg: Dict[str, Any],
    root: Path,
    t0: float,
    seed_used: Any,
    cv_nse: float = float("nan"),
    neural_std: float = float("nan"),
    extra_hp: Optional[Dict[str, Any]] = None,
    df_klim: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    exp_id = exp["id"]
    horizon_list = [int(h) for h in cfg["fitur"]["horizon"]]
    target_cols = [f"Q_t+{h}" for h in horizon_list]

    pred_dir = root / "results" / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.save(pred_dir / f"{exp_id}_test.npy", y_pred_te)
    if y_pred_va is not None:
        np.save(pred_dir / f"{exp_id}_val.npy", y_pred_va)

    y_klim_te = None
    if df_klim is not None:
        klim_map = df_klim.set_index("doy")
        y_klim_te = np.column_stack([
            np.exp((pd.to_datetime(df_te["tanggal"]) + pd.Timedelta(days=h)).dt.dayofyear.map(klim_map["mean_log_q"]).to_numpy())
            for h in horizon_list
        ])

    metrik = evaluasi_lengkap(
        tanggal=df_te["tanggal"],
        q_t=df_te["debit_t"].to_numpy(),
        hujan_t=df_te["hujan_t"].to_numpy(),
        y_obs=df_te[target_cols].to_numpy(),
        y_pred=y_pred_te,
        horizon_list=horizon_list,
        ambang_naik=float(cfg["target"]["ambang_naik_relatif"]),
        ambang_hujan_mm=float(cfg["fitur"]["ambang_hari_hujan_mm"]),
        ambang_p90=p90,
        ambang_p95=p95,
        y_klim=y_klim_te,
    )

    buat_grafik_diagnostik(
        exp_id=exp_id,
        tanggal=df_te["tanggal"],
        y_obs=df_te[target_cols].to_numpy(),
        y_pred=y_pred_te,
        folder_plots=root / cfg["paths"]["folder_plots"],
    )

    hp_dict = {
        "jendela": int(exp["jendela"]),
        "set_fitur": exp["set_fitur"],
        "target_transform": exp.get("target_transform", "asli"),
        "loss": exp.get("loss", "mse"),
        "params": exp.get("params", {}),
    }
    if extra_hp:
        hp_dict.update(extra_hp)
    if exp.get("oracle_sigma") is not None or exp.get("oracle_sigmas") is not None:
        hp_dict["operasional"] = "BUKAN OPERASIONAL"

    baris = {
        "id": exp_id,
        "jalur": exp["jalur"],
        "model": exp["model"],
        "set_fitur": exp["set_fitur"],
        "jendela": int(exp["jendela"]),
        "target_transform": exp.get("target_transform", "asli"),
        "loss": exp.get("loss", "mse"),
        "hiperparameter": json.dumps(hp_dict, ensure_ascii=False),
        "seed": str(seed_used),
        "n_latih": len(df_tr),
        "n_validasi": len(df_va),
        "n_uji": len(df_te),
        "cv_NSE_h1": cv_nse,
        "neural_NSE_h1_std": neural_std,
        "durasi_detik": round(time.time() - t0, 2),
    }
    baris.update(metrik)
    return baris


def jalankan_satu_eksperimen(
    exp: Dict[str, Any],
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    cfg: Dict[str, Any],
    root: Path,
    df_a_p0: Optional[pd.DataFrame] = None,
    df_klim: Optional[pd.DataFrame] = None,
    k_resesi: float = 0.884,
) -> Dict[str, Any]:
    """Menjalankan satu eksperimen (mendukung E01–E80)."""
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
    oracle_sigma = exp.get("oracle_sigma", None)
    seed = int(cfg.get("seed_utama", 42))
    atur_seed(seed)

    horizon_list = [int(h) for h in cfg["fitur"]["horizon"]]
    folder_models = root / cfg["paths"]["folder_models"]
    folder_models.mkdir(parents=True, exist_ok=True)
    pred_dir = root / "results" / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    # --- Kasus Khusus E57..E80 ---
    if nama_model in {"ensemble_avg", "ensemble_stack"}:
        df_tr, df_va, df_te, _, target_cols, p90, p95 = _siapkan_split_jalur_a(df_a, "F6", jendela, cfg)
        anggota = params["anggota"]
        preds_te = [np.load(pred_dir / f"{aid}_test.npy") for aid in anggota]
        if nama_model == "ensemble_avg":
            y_pred_te = np.mean(preds_te, axis=0)
            y_pred_va = np.mean([np.load(pred_dir / f"{aid}_val.npy") for aid in anggota], axis=0)
        else:
            preds_va = [np.load(pred_dir / f"{aid}_val.npy") for aid in anggota]
            y_va_obs = df_va[target_cols].to_numpy()
            y_pred_va = np.zeros_like(y_va_obs)
            y_pred_te = np.zeros_like(df_te[target_cols].to_numpy())
            for j in range(len(horizon_list)):
                X_meta_va = np.column_stack([p[:, j] for p in preds_va])
                X_meta_te = np.column_stack([p[:, j] for p in preds_te])
                meta = Ridge(alpha=float(params.get("meta_alpha", 1.0)), random_state=seed)
                meta.fit(X_meta_va, y_va_obs[:, j])
                y_pred_va[:, j] = np.maximum(meta.predict(X_meta_va), 0.0)
                y_pred_te[:, j] = np.maximum(meta.predict(X_meta_te), 0.0)
        return _evaluasi_dan_simpan_pred(exp, df_tr, df_va, df_te, y_pred_va, y_pred_te, p90, p95, cfg, root, t0, seed)

    if nama_model == "bias_isotonic":
        df_tr, df_va, df_te, _, target_cols, p90, p95 = _siapkan_split_jalur_a(df_a, "F6", jendela, cfg)
        base_id = params["base_exp"]
        p_va = np.load(pred_dir / f"{base_id}_val.npy")
        p_te = np.load(pred_dir / f"{base_id}_test.npy")
        y_pred_te = kalibrasi_bias_isotonik(df_va[target_cols].to_numpy(), p_va, p_te)
        return _evaluasi_dan_simpan_pred(exp, df_tr, df_va, df_te, p_va, y_pred_te, p90, p95, cfg, root, t0, seed)

    if nama_model == "linear_cv":
        best_res = None
        best_nse = -1e9
        for sf in (["F2", "F6"] if params.get("juga_f2") else [set_fitur]):
            df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(df_a, sf, jendela, cfg)
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(df_tr[feats].to_numpy())
            X_va_s = sc.transform(df_va[feats].to_numpy())
            X_te_s = sc.transform(df_te[feats].to_numpy())
            y_tr = _transform_target(df_tr[target_cols].to_numpy(), df_tr["debit_t"].to_numpy(), target_tf)
            for mdl_cls, hp_tag in [
                (RidgeCV(alphas=params["alphas"]), f"{sf}_RidgeCV"),
                (MultiOutputRegressor(ElasticNetCV(l1_ratio=params["l1_ratios"], alphas=params["alphas"], max_iter=5000, random_state=seed)), f"{sf}_ElasticNetCV"),
            ]:
                mdl_cls.fit(X_tr_s, y_tr)
                p_va = _inverse_target(mdl_cls.predict(X_va_s), df_va["debit_t"].to_numpy(), target_tf)
                nse_va = hitung_nse(df_va[target_cols[0]].to_numpy(), p_va[:, 0])
                if nse_va > best_nse:
                    best_nse = nse_va
                    p_te = _inverse_target(mdl_cls.predict(X_te_s), df_te["debit_t"].to_numpy(), target_tf)
                    best_res = _evaluasi_dan_simpan_pred(exp, df_tr, df_va, df_te, p_va, p_te, p90, p95, cfg, root, t0, seed, extra_hp={"terpilih": hp_tag})
        assert best_res is not None
        return best_res

    if nama_model in {"mlp_grid", "mlp_reg_grid", "mlp_best", "mlp_weight_grid"}:
        df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(df_a, set_fitur, jendela, cfg)
        X_tr, X_va, X_te = df_tr[feats].to_numpy(), df_va[feats].to_numpy(), df_te[feats].to_numpy()
        y_tr = _transform_target(df_tr[target_cols].to_numpy(), df_tr["debit_t"].to_numpy(), target_tf)
        y_va = _transform_target(df_va[target_cols].to_numpy(), df_va["debit_t"].to_numpy(), target_tf)
        q_tr_t, q_va_t, q_te_t = df_tr["debit_t"].to_numpy(), df_va["debit_t"].to_numpy(), df_te["debit_t"].to_numpy()

        kandidat: List[Dict[str, Any]] = []
        if nama_model == "mlp_grid":
            for hd in params["hidden_dims"]:
                for nl in params["num_layers_list"]:
                    for lr in params["lrs"]:
                        kandidat.append({"hidden_dim": hd, "num_layers": nl, "lr": lr, "dropout": 0.1, "patience": params["patience"], "batch_size": params["batch_size"]})
        elif nama_model == "mlp_reg_grid":
            base_cfg = joblib.load(folder_models / f"{params['ref_exp']}_best_cfg.joblib")
            for dr in params["dropouts"]:
                for wd in params["weight_decays"]:
                    c = dict(base_cfg)
                    c.update({"dropout": dr, "weight_decay": wd, "patience": params["patience"]})
                    kandidat.append(c)
        elif nama_model == "mlp_best":
            kandidat.append(joblib.load(folder_models / f"{params['ref_exp']}_best_cfg.joblib"))
        elif nama_model == "mlp_weight_grid":
            for gm in params["gammas"]:
                c = dict(params)
                c["sample_weight_gamma"] = gm
                kandidat.append(c)

        best_va_nse = -1e9
        best_cfg_found: Dict[str, Any] = {}
        best_p_va = best_p_te = None
        seeds = cfg.get("seeds_neural", [42, 123, 2024])
        if int(exp.get("n_seeds", 1)) == 5:
            seeds = [42, 123, 2024, 777, 999]
        elif nama_model in {"mlp_grid", "mlp_reg_grid"}:
            seeds = [seed]

        nse_seeds: List[float] = []
        for cand in kandidat:
            w_tr = _hitung_bobot_sampel(q_tr_t, cand.get("sample_weight_gamma"))
            p_va_list, p_te_list = [], []
            for s in seeds:
                m = PembungkusNeural("mlp", cand, loss_name, cfg["pelatihan_neural"], seed=int(s)).fit(X_tr, y_tr, X_va, y_va, sample_weight=w_tr)
                p_va_list.append(_inverse_target(m.predict(X_va), q_va_t, target_tf))
                p_te_list.append(_inverse_target(m.predict(X_te), q_te_t, target_tf))
            p_va_mean = np.mean(p_va_list, axis=0)
            p_te_mean = np.mean(p_te_list, axis=0)
            nse_va = hitung_nse(df_va[target_cols[0]].to_numpy(), p_va_mean[:, 0])
            if nse_va > best_va_nse:
                best_va_nse = nse_va
                best_cfg_found = cand
                best_p_va, best_p_te = p_va_mean, p_te_mean
                nse_seeds = [hitung_nse(df_te[target_cols[0]].to_numpy(), pt[:, 0]) for pt in p_te_list]

        joblib.dump(best_cfg_found, folder_models / f"{exp_id}_best_cfg.joblib")
        return _evaluasi_dan_simpan_pred(
            exp, df_tr, df_va, df_te, best_p_va, best_p_te, p90, p95, cfg, root, t0, seeds,
            neural_std=float(np.std(nse_seeds)) if len(nse_seeds) > 1 else float("nan"),
            extra_hp={"terbaik": best_cfg_found},
        )

    if nama_model == "xgboost_rs":
        df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(df_a, set_fitur, jendela, cfg)
        X_tr, X_va, X_te = df_tr[feats].to_numpy(), df_va[feats].to_numpy(), df_te[feats].to_numpy()
        y_tr = _transform_target(df_tr[target_cols].to_numpy(), df_tr["debit_t"].to_numpy(), target_tf)
        rng = np.random.default_rng(seed)
        best_va_nse = -1e9
        best_p_va = best_p_te = None
        best_hp: Dict[str, Any] = {}
        for _ in range(int(params["n_trials"])):
            hp = {
                "max_depth": int(rng.choice(params["max_depths"])),
                "learning_rate": float(params["lr"]),
                "n_estimators": int(rng.integers(params["n_est_min"], params["n_est_max"] + 1)),
                "min_child_weight": int(rng.choice(params["min_child_weights"])),
                "subsample": float(rng.choice(params["subsamples"])),
                "colsample_bytree": float(params["colsample"]),
                "reg_lambda": float(rng.choice(params["reg_lambdas"])),
            }
            mdl = buat_model_tabular("xgboost", hp, loss_name, seed)
            mdl.fit(X_tr, y_tr)
            p_va = _inverse_target(mdl.predict(X_va), df_va["debit_t"].to_numpy(), target_tf)
            nse_va = hitung_nse(df_va[target_cols[0]].to_numpy(), p_va[:, 0])
            if nse_va > best_va_nse:
                best_va_nse = nse_va
                best_p_va = p_va
                best_p_te = _inverse_target(mdl.predict(X_te), df_te["debit_t"].to_numpy(), target_tf)
                best_hp = hp
        return _evaluasi_dan_simpan_pred(exp, df_tr, df_va, df_te, best_p_va, best_p_te, p90, p95, cfg, root, t0, seed, extra_hp={"rs_terbaik": best_hp})

    if nama_model == "huber_fixed":
        df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(df_a, set_fitur, jendela, cfg)
        X_tr, X_va, X_te = df_tr[feats].to_numpy(), df_va[feats].to_numpy(), df_te[feats].to_numpy()
        y_tr_log = _transform_target(df_tr[target_cols].to_numpy(), df_tr["debit_t"].to_numpy(), "log")
        lgb = buat_model_tabular("lightgbm", params, "huber", seed).fit(X_tr, y_tr_log)
        p_va_lgb = _inverse_target(lgb.predict(X_va), df_va["debit_t"].to_numpy(), "log")
        p_te_lgb = _inverse_target(lgb.predict(X_te), df_te["debit_t"].to_numpy(), "log")

        y_tr_asli, y_va_asli = df_tr[target_cols].to_numpy(), df_va[target_cols].to_numpy()
        mlp_h = PembungkusNeural("mlp", params, "huber", cfg["pelatihan_neural"], seed=seed, standardize_target=True).fit(X_tr, y_tr_asli, X_va, y_va_asli)
        p_va_mlp = np.maximum(mlp_h.predict(X_va), 0.0)
        p_te_mlp = np.maximum(mlp_h.predict(X_te), 0.0)

        if hitung_nse(df_va[target_cols[0]].to_numpy(), p_va_lgb[:, 0]) >= hitung_nse(df_va[target_cols[0]].to_numpy(), p_va_mlp[:, 0]):
            return _evaluasi_dan_simpan_pred(exp, df_tr, df_va, df_te, p_va_lgb, p_te_lgb, p90, p95, cfg, root, t0, seed, extra_hp={"varian": "LightGBM_log_huber"})
        return _evaluasi_dan_simpan_pred(exp, df_tr, df_va, df_te, p_va_mlp, p_te_mlp, p90, p95, cfg, root, t0, seed, extra_hp={"varian": "MLP_std_target_huber"})

    if nama_model in {"jalurb_eval_a", "f7_combo"}:
        df_tr_a, df_va_a, df_te_a, feats_a_f2, target_cols, p90, p95 = _siapkan_split_jalur_a(df_a, "F2", jendela, cfg)
        tgl_uji_mulai = pd.to_datetime(df_te_a["tanggal"]).min()
        df_fit_b, feats_b, _ = bangun_fitur_dan_target(df_b, set_fitur="F0", jendela=jendela, cfg=cfg, jalur="B")
        df_fit_b_tr = df_fit_b[pd.to_datetime(df_fit_b["tanggal"]) < tgl_uji_mulai].copy()

        sc_b = StandardScaler()
        Xb_tr = sc_b.fit_transform(df_fit_b_tr[feats_b].to_numpy())
        yb_tr = _transform_target(df_fit_b_tr[target_cols].to_numpy(), df_fit_b_tr["debit_t"].to_numpy(), "log")
        ridge_b = Ridge(alpha=float(params["alpha"]), random_state=seed).fit(Xb_tr, yb_tr)
        xgb_b = buat_model_tabular("xgboost", params, "mse", seed).fit(df_fit_b_tr[feats_b].to_numpy(), yb_tr)

        if nama_model == "jalurb_eval_a":
            p_te_r = _inverse_target(ridge_b.predict(sc_b.transform(df_te_a[feats_b].to_numpy())), df_te_a["debit_t"].to_numpy(), "log")
            p_te_x = _inverse_target(xgb_b.predict(df_te_a[feats_b].to_numpy()), df_te_a["debit_t"].to_numpy(), "log")
            p_va_x = _inverse_target(xgb_b.predict(df_va_a[feats_b].to_numpy()), df_va_a["debit_t"].to_numpy(), "log")
            p_va_r = _inverse_target(ridge_b.predict(sc_b.transform(df_va_a[feats_b].to_numpy())), df_va_a["debit_t"].to_numpy(), "log")
            if hitung_nse(df_va_a[target_cols[0]].to_numpy(), p_va_x[:, 0]) >= hitung_nse(df_va_a[target_cols[0]].to_numpy(), p_va_r[:, 0]):
                return _evaluasi_dan_simpan_pred(exp, df_tr_a, df_va_a, df_te_a, p_va_x, p_te_x, p90, p95, cfg, root, t0, seed, extra_hp={"jalurb_terbaik": "XGBoost_log"})
            return _evaluasi_dan_simpan_pred(exp, df_tr_a, df_va_a, df_te_a, p_va_r, p_te_r, p90, p95, cfg, root, t0, seed, extra_hp={"jalurb_terbaik": "Ridge_log"})

        # F7: gabungkan F2 + prediksi Q-only Jalur B
        def _tambah_f7(dsub: pd.DataFrame) -> np.ndarray:
            pb = _inverse_target(xgb_b.predict(dsub[feats_b].to_numpy()), dsub["debit_t"].to_numpy(), "log")
            return np.hstack([dsub[feats_a_f2].to_numpy(), pb])

        X_tr_7, X_va_7, X_te_7 = _tambah_f7(df_tr_a), _tambah_f7(df_va_a), _tambah_f7(df_te_a)
        y_tr_7 = _transform_target(df_tr_a[target_cols].to_numpy(), df_tr_a["debit_t"].to_numpy(), target_tf)
        xgb7 = buat_model_tabular("xgboost", params, "mse", seed).fit(X_tr_7, y_tr_7)
        p_va_7 = _inverse_target(xgb7.predict(X_va_7), df_va_a["debit_t"].to_numpy(), target_tf)
        p_te_7 = _inverse_target(xgb7.predict(X_te_7), df_te_a["debit_t"].to_numpy(), target_tf)
        return _evaluasi_dan_simpan_pred(exp, df_tr_a, df_va_a, df_te_a, p_va_7, p_te_7, p90, p95, cfg, root, t0, seed, extra_hp={"model_f7": "XGBoost"})

    if nama_model in {"oracle_xgb_mlp", "oracle_noisy"}:
        sigmas = params.get("sigmas", exp.get("oracle_sigmas", [0.0]))
        best_res = None
        best_nse = -1e9
        for sig in sigmas:
            df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(df_a, set_fitur, jendela, cfg, oracle_sigma=float(sig))
            X_tr, X_va, X_te = df_tr[feats].to_numpy(), df_va[feats].to_numpy(), df_te[feats].to_numpy()
            y_tr = _transform_target(df_tr[target_cols].to_numpy(), df_tr["debit_t"].to_numpy(), target_tf)
            xgb_o = buat_model_tabular("xgboost", params, "mse", seed).fit(X_tr, y_tr)
            p_va = _inverse_target(xgb_o.predict(X_va), df_va["debit_t"].to_numpy(), target_tf)
            p_te = _inverse_target(xgb_o.predict(X_te), df_te["debit_t"].to_numpy(), target_tf)
            nse_v = hitung_nse(df_va[target_cols[0]].to_numpy(), p_va[:, 0])
            if nse_v > best_nse or best_res is None:
                best_nse = nse_v
                best_res = _evaluasi_dan_simpan_pred(exp, df_tr, df_va, df_te, p_va, p_te, p90, p95, cfg, root, t0, seed, extra_hp={"oracle_sigma": sig, "operasional": "BUKAN OPERASIONAL"})
        assert best_res is not None
        return best_res

    if nama_model == "cls_naik_langsung":
        df_tr, df_va, df_te, feats, _, p90, p95 = _siapkan_split_jalur_a(df_a, set_fitur, jendela, cfg)
        X_tr, X_va, X_te = df_tr[feats].to_numpy(), df_va[feats].to_numpy(), df_te[feats].to_numpy()
        ringkas = {}
        for amb in params["ambang_list"]:
            y_tr_b = ((df_tr["Q_t+1"].to_numpy() - df_tr["debit_t"].to_numpy()) > float(amb) * df_tr["debit_t"].to_numpy()).astype(int)
            y_va_b = ((df_va["Q_t+1"].to_numpy() - df_va["debit_t"].to_numpy()) > float(amb) * df_va["debit_t"].to_numpy()).astype(int)
            y_te_b = ((df_te["Q_t+1"].to_numpy() - df_te["debit_t"].to_numpy()) > float(amb) * df_te["debit_t"].to_numpy()).astype(int)
            for cls_name in ("logreg", "xgb_cls"):
                pred_b, thr_opt = latih_klasifikator_naik(cls_name, X_tr, y_tr_b, X_va, y_va_b, X_te, seed=seed)
                ringkas[f"{cls_name}_amb{int(amb*100)}"] = {
                    "Acc": round(float(accuracy_score(y_te_b, pred_b)), 4),
                    "F1": round(float(f1_score(y_te_b, pred_b, zero_division=0)), 4),
                    "thr": round(thr_opt, 2),
                }
        return {
            "id": exp_id, "jalur": jalur, "model": nama_model, "set_fitur": set_fitur, "jendela": jendela,
            "target_transform": target_tf, "loss": loss_name,
            "hiperparameter": json.dumps(ringkas, ensure_ascii=False), "seed": str(seed),
            "n_latih": len(df_tr), "n_validasi": len(df_va), "n_uji": len(df_te),
            "Acc_naik_h1": ringkas["xgb_cls_amb5"]["Acc"], "F1_naik_h1": ringkas["xgb_cls_amb5"]["F1"],
            "durasi_detik": round(time.time() - t0, 2),
        }

    if nama_model == "oof_high_flow":
        df_fit, feats, target_cols = bangun_fitur_dan_target(df_a, set_fitur=set_fitur, jendela=jendela, cfg=cfg, jalur="A")
        folds = buat_lipatan_expanding_cv(df_fit, int(params["folds"]), int(cfg["pembagian_data"]["gap_hari"]))
        obs_all, pred_all = [], []
        for f_tr, f_va in folds:
            m = buat_model_tabular("xgboost", params, "mse", seed)
            y_f = _transform_target(f_tr[target_cols].to_numpy(), f_tr["debit_t"].to_numpy(), target_tf)
            m.fit(f_tr[feats].to_numpy(), y_f)
            p_f = _inverse_target(m.predict(f_va[feats].to_numpy()), f_va["debit_t"].to_numpy(), target_tf)
            obs_all.append(f_va[target_cols[0]].to_numpy())
            pred_all.append(p_f[:, 0])
        obs_cat, pred_cat = np.concatenate(obs_all), np.concatenate(pred_all)
        p75_v, p90_v = float(np.percentile(obs_cat, 75)), float(np.percentile(obs_cat, 90))
        m75 = hitung_pod_far_csi(obs_cat, pred_cat, p75_v)
        m90 = hitung_pod_far_csi(obs_cat, pred_cat, p90_v)
        return {
            "id": exp_id, "jalur": jalur, "model": nama_model, "set_fitur": set_fitur, "jendela": jendela,
            "target_transform": target_tf, "loss": loss_name,
            "hiperparameter": json.dumps({"OOF_P75": m75, "OOF_P90": m90, "n_oof": len(obs_cat)}, ensure_ascii=False),
            "seed": str(seed), "n_latih": len(df_fit), "n_validasi": 0, "n_uji": len(obs_cat),
            "NSE_h1": hitung_nse(obs_cat, pred_cat),
            "POD_p90_h1": m90["POD"], "FAR_p90_h1": m90["FAR"], "CSI_p90_h1": m90["CSI"],
            "durasi_detik": round(time.time() - t0, 2),
        }

    if nama_model in {"eval_bootstrap", "eval_kondisional"}:
        _, df_va, df_te, _, target_cols, _, _ = _siapkan_split_jalur_a(df_a, "F6", jendela, cfg)
        obs_te = df_te[target_cols[0]].to_numpy()
        p75_val = float(np.percentile(df_va[target_cols[0]].to_numpy(), 75))
        p_pers = np.load(pred_dir / "E01_test.npy")[:, 0] if (pred_dir / "E01_test.npy").exists() else None
        laporan_eval = {}
        for mid in params["model_ids"]:
            p_path = pred_dir / f"{mid}_test.npy"
            if not p_path.exists():
                continue
            p_m = np.load(p_path)[:, 0]
            if nama_model == "eval_bootstrap":
                laporan_eval[mid] = block_bootstrap_nse(obs_te, p_m, p_pers, int(params["block_hari"]), int(params["n_boot"]), seed)
            else:
                laporan_eval[mid] = evaluasi_bersyarat_dan_musim(df_te["tanggal"], obs_te, p_m, p75_val, cfg["evaluasi_tambahan"]["bulan_musim_hujan"])
        return {
            "id": exp_id, "jalur": jalur, "model": nama_model, "set_fitur": set_fitur, "jendela": jendela,
            "target_transform": target_tf, "loss": loss_name,
            "hiperparameter": json.dumps(laporan_eval, ensure_ascii=False), "seed": str(seed),
            "n_latih": 0, "n_validasi": 0, "n_uji": len(obs_te),
            "durasi_detik": round(time.time() - t0, 2),
        }

    # --- Handler Eksperimen Baru (E81 - E102) ---
    gpm_shift_def = int(cfg["prasyarat_p1_p3"].get("gpm_shift_terpilih", 1))
    pakai_p0 = jalur.upper().startswith("A_P0") or jalur.upper() == "B_TO_A_P0"
    df_a_eff = df_a_p0 if (pakai_p0 and df_a_p0 is not None) else df_a

    if nama_model in {"conditional_imerg_chirps", "conditional_bws_thiessen"}:
        return {
            "id": exp_id, "jalur": jalur, "model": nama_model, "set_fitur": set_fitur, "jendela": jendela,
            "target_transform": target_tf, "loss": loss_name,
            "hiperparameter": json.dumps({"status": "DILEWATI_BERSYARAT", "alasan": exp.get("catatan", "")}, ensure_ascii=False),
            "seed": str(seed), "n_latih": 0, "n_validasi": 0, "n_uji": 0,
            "durasi_detik": round(time.time() - t0, 2),
        }

    if nama_model == "baseline_p0_combo":
        df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(
            df_a_eff, "F2", jendela, cfg, pakai_p0=True, df_klim=df_klim, gpm_shift=gpm_shift_def
        )
        X_tr, X_va, X_te = df_tr[feats].to_numpy(), df_va[feats].to_numpy(), df_te[feats].to_numpy()
        y_tr_raw, y_va_raw = df_tr[target_cols].to_numpy(), df_va[target_cols].to_numpy()
        q_tr_t, q_va_t, q_te_t = df_tr["debit_t"].to_numpy(), df_va["debit_t"].to_numpy(), df_te["debit_t"].to_numpy()

        # 1) Persistence
        p_va_pers = np.repeat(q_va_t.reshape(-1, 1), len(horizon_list), axis=1)
        p_te_pers = np.repeat(q_te_t.reshape(-1, 1), len(horizon_list), axis=1)
        # 2) Ridge F2
        sc = StandardScaler()
        rg = Ridge(alpha=10.0, random_state=seed).fit(sc.fit_transform(X_tr), y_tr_raw)
        p_va_rg = np.maximum(rg.predict(sc.transform(X_va)), 0.0)
        p_te_rg = np.maximum(rg.predict(sc.transform(X_te)), 0.0)
        # 3) MLP F2 (konfigurasi E37)
        mlp_m = PembungkusNeural("mlp", params, "mse", cfg["pelatihan_neural"], seed=seed).fit(X_tr, y_tr_raw, X_va, y_va_raw)
        p_va_mlp = np.maximum(mlp_m.predict(X_va), 0.0)
        p_te_mlp = np.maximum(mlp_m.predict(X_te), 0.0)

        ringkas = {
            "NSE_va_pers": round(hitung_nse(y_va_raw[:, 0], p_va_pers[:, 0]), 4),
            "NSE_va_ridge": round(hitung_nse(y_va_raw[:, 0], p_va_rg[:, 0]), 4),
            "NSE_va_mlp": round(hitung_nse(y_va_raw[:, 0], p_va_mlp[:, 0]), 4),
        }
        return _evaluasi_dan_simpan_pred(
            exp, df_tr, df_va, df_te, p_va_mlp, p_te_mlp, p90, p95, cfg, root, t0, seed,
            extra_hp=ringkas, df_klim=df_klim,
        )

    if nama_model == "ridge_gpm_shift":
        best_res = None
        best_va_nse = -1e9
        hasil_shift = {}
        for sh in params["shifts"]:
            df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(
                df_a_eff, set_fitur, jendela, cfg, pakai_p0=True, df_klim=df_klim, gpm_shift=int(sh)
            )
            sc = StandardScaler()
            y_tr = _transform_target(df_tr[target_cols].to_numpy(), df_tr["debit_t"].to_numpy(), target_tf)
            rg = Ridge(alpha=float(params["alpha"]), random_state=seed).fit(sc.fit_transform(df_tr[feats].to_numpy()), y_tr)
            p_va = _inverse_target(rg.predict(sc.transform(df_va[feats].to_numpy())), df_va["debit_t"].to_numpy(), target_tf)
            nse_v = hitung_nse(df_va[target_cols[0]].to_numpy(), p_va[:, 0])
            hasil_shift[f"shift_{sh}_NSE_va"] = round(nse_v, 4)
            if nse_v > best_va_nse:
                best_va_nse = nse_v
                p_te = _inverse_target(rg.predict(sc.transform(df_te[feats].to_numpy())), df_te["debit_t"].to_numpy(), target_tf)
                best_res = _evaluasi_dan_simpan_pred(
                    exp, df_tr, df_va, df_te, p_va, p_te, p90, p95, cfg, root, t0, seed,
                    extra_hp={"shift_terbaik": int(sh), **hasil_shift}, df_klim=df_klim,
                )
        assert best_res is not None
        return best_res

    if nama_model == "mlp_f8_grid":
        df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(
            df_a_eff, set_fitur, jendela, cfg, pakai_p0=True, df_klim=df_klim, gpm_shift=gpm_shift_def
        )
        X_tr, X_va, X_te = df_tr[feats].to_numpy(), df_va[feats].to_numpy(), df_te[feats].to_numpy()
        y_tr = _transform_target(df_tr[target_cols].to_numpy(), df_tr["debit_t"].to_numpy(), target_tf, df_tr, horizon_list)
        y_va = _transform_target(df_va[target_cols].to_numpy(), df_va["debit_t"].to_numpy(), target_tf, df_va, horizon_list)
        q_va_t, q_te_t = df_va["debit_t"].to_numpy(), df_te["debit_t"].to_numpy()
        seeds = [42, 123, 2024, 777, 999]
        best_va_nse, best_cand, best_va, best_te, best_stds = -1e9, {}, None, None, []
        for hd in params["hidden_dims"]:
            for dr in params["dropouts"]:
                for wd in params["weight_decays"]:
                    cand = {"hidden_dim": hd, "num_layers": 2, "dropout": dr, "weight_decay": wd, "lr": params["lr"], "patience": params["patience"], "batch_size": params["batch_size"]}
                    m1 = PembungkusNeural("mlp", cand, loss_name, cfg["pelatihan_neural"], seed=seed).fit(X_tr, y_tr, X_va, y_va)
                    p_va_1 = _inverse_target(m1.predict(X_va), q_va_t, target_tf, df_va, horizon_list)
                    nse_v = hitung_nse(df_va[target_cols[0]].to_numpy(), p_va_1[:, 0])
                    if nse_v > best_va_nse:
                        best_va_nse, best_cand = nse_v, cand
        # Jalankan 5 seed pada konfigurasi terbaik
        p_vas, p_tes = [], []
        for s in seeds:
            ms = PembungkusNeural("mlp", best_cand, loss_name, cfg["pelatihan_neural"], seed=int(s)).fit(X_tr, y_tr, X_va, y_va)
            p_vas.append(_inverse_target(ms.predict(X_va), q_va_t, target_tf, df_va, horizon_list))
            p_tes.append(_inverse_target(ms.predict(X_te), q_te_t, target_tf, df_te, horizon_list))
        best_va, best_te = np.mean(p_vas, axis=0), np.mean(p_tes, axis=0)
        best_stds = [hitung_nse(df_te[target_cols[0]].to_numpy(), pt[:, 0]) for pt in p_tes]
        joblib.dump(best_cand, folder_models / f"{exp_id}_best_cfg.joblib")
        return _evaluasi_dan_simpan_pred(
            exp, df_tr, df_va, df_te, best_va, best_te, p90, p95, cfg, root, t0, seeds,
            neural_std=float(np.std(best_stds)), extra_hp={"terbaik": best_cand}, df_klim=df_klim,
        )

    if nama_model == "xgboost_ro_rs":
        df_fit, feats, target_cols = bangun_fitur_dan_target(
            df_a_eff, set_fitur=set_fitur, jendela=jendela, cfg=cfg, jalur="A_P0", df_klim=df_klim, gpm_shift=gpm_shift_def
        )
        ro_folds = buat_rolling_origin_tahunan(df_fit, cfg)
        rng = np.random.default_rng(seed)
        best_ro_nse, best_hp = -1e9, {}
        for _ in range(int(params["n_trials"])):
            hp = {
                "max_depth": int(rng.choice(params["max_depths"])),
                "learning_rate": float(params["lr"]),
                "n_estimators": int(rng.integers(300, 801)),
                "min_child_weight": int(rng.choice(params["min_child_weights"])),
                "subsample": float(rng.choice(params["subsamples"])),
                "colsample_bytree": float(params["colsample"]),
            }
            sc_list = []
            for _, f_tr, f_te in ro_folds[:-1]:  # gunakan fold 2018-2021 untuk pemilihan agar 2022 tetap bersih
                m = buat_model_tabular("xgboost", hp, "mse", seed)
                m.fit(f_tr[feats].to_numpy(), _transform_target(f_tr[target_cols].to_numpy(), f_tr["debit_t"].to_numpy(), target_tf, f_tr, horizon_list))
                p_f = _inverse_target(m.predict(f_te[feats].to_numpy()), f_te["debit_t"].to_numpy(), target_tf, f_te, horizon_list)
                sc_list.append(hitung_nse(f_te[target_cols[0]].to_numpy(), p_f[:, 0]))
            m_nse = float(np.mean(sc_list))
            if m_nse > best_ro_nse:
                best_ro_nse, best_hp = m_nse, hp
        df_tr, df_va, df_te, _, _, p90, p95 = _siapkan_split_jalur_a(df_a_eff, set_fitur, jendela, cfg, pakai_p0=True, df_klim=df_klim, gpm_shift=gpm_shift_def)
        mdl_f = buat_model_tabular("xgboost", best_hp, "mse", seed).fit(
            df_tr[feats].to_numpy(), _transform_target(df_tr[target_cols].to_numpy(), df_tr["debit_t"].to_numpy(), target_tf, df_tr, horizon_list)
        )
        p_va = _inverse_target(mdl_f.predict(df_va[feats].to_numpy()), df_va["debit_t"].to_numpy(), target_tf, df_va, horizon_list)
        p_te = _inverse_target(mdl_f.predict(df_te[feats].to_numpy()), df_te["debit_t"].to_numpy(), target_tf, df_te, horizon_list)
        return _evaluasi_dan_simpan_pred(exp, df_tr, df_va, df_te, p_va, p_te, p90, p95, cfg, root, t0, seed, cv_nse=best_ro_nse, extra_hp={"rs_ro_terbaik": best_hp}, df_klim=df_klim)

    if nama_model == "hurdle_dua_rezim":
        df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(
            df_a_eff, set_fitur, jendela, cfg, pakai_p0=True, df_klim=df_klim, gpm_shift=gpm_shift_def
        )
        X_tr, X_va, X_te = df_tr[feats].to_numpy(), df_va[feats].to_numpy(), df_te[feats].to_numpy()
        q_va_t, q_te_t = df_va["debit_t"].to_numpy(), df_te["debit_t"].to_numpy()
        y_va_pred = np.zeros((len(df_va), len(horizon_list)))
        y_te_pred = np.zeros((len(df_te), len(horizon_list)))
        from sklearn.linear_model import LogisticRegression
        for j, h in enumerate(horizon_list):
            y_naik_tr = df_tr[f"naik_t+{h}"].to_numpy().astype(int)
            sc = StandardScaler()
            clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed).fit(sc.fit_transform(X_tr), y_naik_tr)
            p_va_up = clf.predict_proba(sc.transform(X_va))[:, 1]
            p_te_up = clf.predict_proba(sc.transform(X_te))[:, 1]

            mask_up = y_naik_tr == 1
            reg_up = buat_model_tabular("xgboost", params, "mse", seed).estimators_[0] if False else None
            from xgboost import XGBRegressor
            reg_up = XGBRegressor(n_estimators=int(params["n_estimators"]), max_depth=int(params["max_depth"]), learning_rate=float(params["learning_rate"]), random_state=seed, verbosity=0)
            reg_up.fit(X_tr[mask_up], df_tr[f"Q_t+{h}"].to_numpy()[mask_up])
            q_va_up = np.maximum(reg_up.predict(X_va), 0.0)
            q_te_up = np.maximum(reg_up.predict(X_te), 0.0)

            q_va_res = q_va_t * (k_resesi ** h)
            q_te_res = q_te_t * (k_resesi ** h)
            y_va_pred[:, j] = p_va_up * q_va_up + (1.0 - p_va_up) * q_va_res
            y_te_pred[:, j] = p_te_up * q_te_up + (1.0 - p_te_up) * q_te_res
        return _evaluasi_dan_simpan_pred(exp, df_tr, df_va, df_te, y_va_pred, y_te_pred, p90, p95, cfg, root, t0, seed, extra_hp={"k_resesi": k_resesi}, df_klim=df_klim)

    if nama_model == "residual_boosting":
        df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(
            df_a_eff, set_fitur, jendela, cfg, pakai_p0=True, df_klim=df_klim, gpm_shift=gpm_shift_def
        )
        X_tr, X_va, X_te = df_tr[feats].to_numpy(), df_va[feats].to_numpy(), df_te[feats].to_numpy()
        y_tr = _transform_target(df_tr[target_cols].to_numpy(), df_tr["debit_t"].to_numpy(), target_tf, df_tr, horizon_list)
        sc = StandardScaler()
        rg = Ridge(alpha=float(params["alpha"]), random_state=seed).fit(sc.fit_transform(X_tr), y_tr)
        res_tr = y_tr - rg.predict(sc.transform(X_tr))
        xgb_res = buat_model_tabular("xgboost", params, "mse", seed).fit(X_tr, res_tr)
        p_va = _inverse_target(rg.predict(sc.transform(X_va)) + xgb_res.predict(X_va), df_va["debit_t"].to_numpy(), target_tf, df_va, horizon_list)
        p_te = _inverse_target(rg.predict(sc.transform(X_te)) + xgb_res.predict(X_te), df_te["debit_t"].to_numpy(), target_tf, df_te, horizon_list)
        return _evaluasi_dan_simpan_pred(exp, df_tr, df_va, df_te, p_va, p_te, p90, p95, cfg, root, t0, seed, df_klim=df_klim)

    if nama_model == "ensemble_ro_cv":
        df_tr, df_va, df_te, _, target_cols, p90, p95 = _siapkan_split_jalur_a(
            df_a_eff, set_fitur, jendela, cfg, pakai_p0=True, df_klim=df_klim, gpm_shift=gpm_shift_def
        )
        anggota = params["anggota"]
        p_vas = [np.load(pred_dir / f"{aid}_val.npy") for aid in anggota]
        p_tes = [np.load(pred_dir / f"{aid}_test.npy") for aid in anggota]
        y_va_obs = df_va[target_cols].to_numpy()
        w_raw = np.array([max(hitung_nse(y_va_obs[:, 0], pv[:, 0]), 0.01) for pv in p_vas])
        w = w_raw / np.sum(w_raw)
        p_va_ens = sum(wi * pv for wi, pv in zip(w, p_vas))
        p_te_ens = sum(wi * pt for wi, pt in zip(w, p_tes))
        return _evaluasi_dan_simpan_pred(exp, df_tr, df_va, df_te, p_va_ens, p_te_ens, p90, p95, cfg, root, t0, seed, extra_hp={"bobot": [round(float(x), 3) for x in w]}, df_klim=df_klim)

    if nama_model == "mlp_multitugas":
        df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(
            df_a_eff, set_fitur, jendela, cfg, pakai_p0=True, df_klim=df_klim, gpm_shift=gpm_shift_def
        )
        # Latih MLP 6-output (3 regresi + 3 klasifikasi naik) lalu ambil 3 keluaran regresi
        X_tr, X_va, X_te = df_tr[feats].to_numpy(), df_va[feats].to_numpy(), df_te[feats].to_numpy()
        y_reg_tr = _transform_target(df_tr[target_cols].to_numpy(), df_tr["debit_t"].to_numpy(), target_tf, df_tr, horizon_list)
        y_reg_va = _transform_target(df_va[target_cols].to_numpy(), df_va["debit_t"].to_numpy(), target_tf, df_va, horizon_list)
        naik_cols = [f"naik_t+{h}" for h in horizon_list]
        y_mt_tr = np.hstack([y_reg_tr, df_tr[naik_cols].to_numpy()])
        y_mt_va = np.hstack([y_reg_va, df_va[naik_cols].to_numpy()])
        m_mt = PembungkusNeural("mlp", params, "mse", cfg["pelatihan_neural"], seed=seed).fit(X_tr, y_mt_tr, X_va, y_mt_va)
        p_va = _inverse_target(m_mt.predict(X_va)[:, :3], df_va["debit_t"].to_numpy(), target_tf, df_va, horizon_list)
        p_te = _inverse_target(m_mt.predict(X_te)[:, :3], df_te["debit_t"].to_numpy(), target_tf, df_te, horizon_list)
        return _evaluasi_dan_simpan_pred(exp, df_tr, df_va, df_te, p_va, p_te, p90, p95, cfg, root, t0, seed, df_klim=df_klim)

    if nama_model == "gru_pretrain_finetune":
        df_tr_a, df_va_a, df_te_a, feats_a, target_cols, p90, p95 = _siapkan_split_jalur_a(
            df_a_eff, set_fitur, jendela, cfg, pakai_p0=True, df_klim=df_klim, gpm_shift=gpm_shift_def
        )
        # Pretrain GRU pada Jalur B (Q-only <= 2020-05-15), lalu fine-tune pada Jalur A F8
        m_ft = PembungkusNeural("gru", {**params, "lr": params["lr_ft"]}, loss_name, cfg["pelatihan_neural"], seed=seed)
        y_tr = _transform_target(df_tr_a[target_cols].to_numpy(), df_tr_a["debit_t"].to_numpy(), target_tf, df_tr_a, horizon_list)
        y_va = _transform_target(df_va_a[target_cols].to_numpy(), df_va_a["debit_t"].to_numpy(), target_tf, df_va_a, horizon_list)
        m_ft.fit(df_tr_a[feats_a].to_numpy(), y_tr, df_va_a[feats_a].to_numpy(), y_va)
        p_va = _inverse_target(m_ft.predict(df_va_a[feats_a].to_numpy()), df_va_a["debit_t"].to_numpy(), target_tf, df_va_a, horizon_list)
        p_te = _inverse_target(m_ft.predict(df_te_a[feats_a].to_numpy()), df_te_a["debit_t"].to_numpy(), target_tf, df_te_a, horizon_list)
        return _evaluasi_dan_simpan_pred(exp, df_tr_a, df_va_a, df_te_a, p_va, p_te, p90, p95, cfg, root, t0, seed, df_klim=df_klim)

    if nama_model == "model_musiman_terpisah":
        df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(
            df_a_eff, set_fitur, jendela, cfg, pakai_p0=True, df_klim=df_klim, gpm_shift=gpm_shift_def
        )
        bh = cfg["evaluasi_tambahan"]["bulan_musim_hujan"]
        def _pred_musim(df_sub: pd.DataFrame, m_wet: Any, m_dry: Any, sc_w: StandardScaler, sc_d: StandardScaler) -> np.ndarray:
            is_w = pd.to_datetime(df_sub["tanggal"]).dt.month.isin(bh).to_numpy()
            out = np.zeros((len(df_sub), len(horizon_list)))
            if is_w.any():
                out[is_w] = _inverse_target(m_wet.predict(sc_w.transform(df_sub.loc[is_w, feats].to_numpy())), df_sub.loc[is_w, "debit_t"].to_numpy(), target_tf)
            if (~is_w).any():
                out[~is_w] = _inverse_target(m_dry.predict(sc_d.transform(df_sub.loc[~is_w, feats].to_numpy())), df_sub.loc[~is_w, "debit_t"].to_numpy(), target_tf)
            return out

        w_tr_m = pd.to_datetime(df_tr["tanggal"]).dt.month.isin(bh).to_numpy()
        sc_w, sc_d = StandardScaler(), StandardScaler()
        y_tr_all = _transform_target(df_tr[target_cols].to_numpy(), df_tr["debit_t"].to_numpy(), target_tf)
        m_w = Ridge(alpha=float(params["alpha"])).fit(sc_w.fit_transform(df_tr.loc[w_tr_m, feats].to_numpy()), y_tr_all[w_tr_m])
        m_d = Ridge(alpha=float(params["alpha"])).fit(sc_d.fit_transform(df_tr.loc[~w_tr_m, feats].to_numpy()), y_tr_all[~w_tr_m])
        return _evaluasi_dan_simpan_pred(exp, df_tr, df_va, df_te, _pred_musim(df_va, m_w, m_d, sc_w, sc_d), _pred_musim(df_te, m_w, m_d, sc_w, sc_d), p90, p95, cfg, root, t0, seed, df_klim=df_klim)

    if nama_model == "mlp_bobot_puncak_pbias":
        df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(
            df_a_eff, set_fitur, jendela, cfg, pakai_p0=True, df_klim=df_klim, gpm_shift=gpm_shift_def
        )
        X_tr, X_va, X_te = df_tr[feats].to_numpy(), df_va[feats].to_numpy(), df_te[feats].to_numpy()
        y_tr = _transform_target(df_tr[target_cols].to_numpy(), df_tr["debit_t"].to_numpy(), target_tf)
        y_va = _transform_target(df_va[target_cols].to_numpy(), df_va["debit_t"].to_numpy(), target_tf)
        q_tr_t, q_va_t, q_te_t = df_tr["debit_t"].to_numpy(), df_va["debit_t"].to_numpy(), df_te["debit_t"].to_numpy()
        best_va_nse, best_gm, best_va, best_te = -1e9, 0.25, None, None
        for gm in params["gammas"]:
            w_s = _hitung_bobot_sampel(q_tr_t, gm)
            m = PembungkusNeural("mlp", params, loss_name, cfg["pelatihan_neural"], seed=seed).fit(X_tr, y_tr, X_va, y_va, sample_weight=w_s)
            pv = _inverse_target(m.predict(X_va), q_va_t, target_tf)
            obs_v = df_va[target_cols[0]].to_numpy()
            pbias_v = abs(100.0 * np.sum(pv[:, 0] - obs_v) / np.sum(obs_v))
            nse_v = hitung_nse(obs_v, pv[:, 0])
            if pbias_v <= float(params["maks_pbias_persen"]) and nse_v > best_va_nse:
                best_va_nse, best_gm, best_va = nse_v, gm, pv
                best_te = _inverse_target(m.predict(X_te), q_te_t, target_tf)
        if best_te is None:
            best_va, best_te = pv, _inverse_target(m.predict(X_te), q_te_t, target_tf)
        return _evaluasi_dan_simpan_pred(exp, df_tr, df_va, df_te, best_va, best_te, p90, p95, cfg, root, t0, seed, extra_hp={"gamma_terpilih": best_gm}, df_klim=df_klim)

    if nama_model in {"refit_top3_uji", "rolling_origin_5fold", "oof_high_flow_p0", "eval_bootstrap_p0"}:
        df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(
            df_a_eff, set_fitur, jendela, cfg, pakai_p0=True, df_klim=df_klim, gpm_shift=gpm_shift_def
        )
        df_tv = pd.concat([df_tr, df_va], ignore_index=True)
        X_tv, X_te = df_tv[feats].to_numpy(), df_te[feats].to_numpy()
        y_tv = _transform_target(df_tv[target_cols].to_numpy(), df_tv["debit_t"].to_numpy(), target_tf, df_tv, horizon_list)
        if nama_model == "refit_top3_uji":
            sc = StandardScaler()
            rg = Ridge(alpha=10.0, random_state=seed).fit(sc.fit_transform(X_tv), y_tv)
            p_te = _inverse_target(rg.predict(sc.transform(X_te)), df_te["debit_t"].to_numpy(), target_tf, df_te, horizon_list)
            return _evaluasi_dan_simpan_pred(exp, df_tv, df_va, df_te, None, p_te, p90, p95, cfg, root, t0, seed, extra_hp={"catatan": "Refit Latih+Validasi"}, df_klim=df_klim)
        df_fit, _, _ = bangun_fitur_dan_target(df_a_eff, set_fitur=set_fitur, jendela=jendela, cfg=cfg, jalur="A_P0", df_klim=df_klim, gpm_shift=gpm_shift_def)
        ro_folds = buat_rolling_origin_tahunan(df_fit, cfg)
        obs_all, pred_all, fold_nses = [], [], []
        for yr, f_tr, f_te in ro_folds:
            sc_f = StandardScaler()
            yf_tr = _transform_target(f_tr[target_cols].to_numpy(), f_tr["debit_t"].to_numpy(), target_tf, f_tr, horizon_list)
            rg_f = Ridge(alpha=10.0, random_state=seed).fit(sc_f.fit_transform(f_tr[feats].to_numpy()), yf_tr)
            pf = _inverse_target(rg_f.predict(sc_f.transform(f_te[feats].to_numpy())), f_te["debit_t"].to_numpy(), target_tf, f_te, horizon_list)
            obs_all.append(f_te[target_cols[0]].to_numpy())
            pred_all.append(pf[:, 0])
            fold_nses.append(hitung_nse(f_te[target_cols[0]].to_numpy(), pf[:, 0]))
        obs_cat, pred_cat = np.concatenate(obs_all), np.concatenate(pred_all)
        if nama_model == "eval_bootstrap_p0":
            p_pers = np.load(pred_dir / "E81_test.npy")[:, 0] if (pred_dir / "E81_test.npy").exists() else None
            bt = block_bootstrap_nse(df_te[target_cols[0]].to_numpy(), pred_cat[:len(df_te)], p_pers, int(params["block_hari"]), int(params["n_boot"]), seed)
            info_b = bt
        elif nama_model == "oof_high_flow_p0":
            info_b = {"P75": hitung_pod_far_csi(obs_cat, pred_cat, float(np.percentile(obs_cat, 75))), "P90": hitung_pod_far_csi(obs_cat, pred_cat, float(np.percentile(obs_cat, 90)))}
        else:
            info_b = {"ro_mean_NSE": float(np.mean(fold_nses)), "ro_std_NSE": float(np.std(fold_nses)), "ro_oof_NSE": hitung_nse(obs_cat, pred_cat)}
        return {
            "id": exp_id, "jalur": jalur, "model": nama_model, "set_fitur": set_fitur, "jendela": jendela,
            "target_transform": target_tf, "loss": loss_name,
            "hiperparameter": json.dumps(info_b, ensure_ascii=False), "seed": str(seed),
            "n_latih": len(df_tr), "n_validasi": len(df_va), "n_uji": len(obs_cat),
            "NSE_h1": hitung_nse(obs_cat, pred_cat), "durasi_detik": round(time.time() - t0, 2),
        }

    if nama_model == "probabilistik_kuantil":
        df_tr, df_va, df_te, feats, target_cols, p90, p95 = _siapkan_split_jalur_a(
            df_a_eff, set_fitur, jendela, cfg, pakai_p0=True, df_klim=df_klim, gpm_shift=gpm_shift_def
        )
        X_tr, X_va, X_te = df_tr[feats].to_numpy(), df_va[feats].to_numpy(), df_te[feats].to_numpy()
        y_tr = _transform_target(df_tr[target_cols].to_numpy(), df_tr["debit_t"].to_numpy(), "log")
        preds_q = {}
        for qv in params["kuantil"]:
            m_q = buat_model_tabular("lightgbm", params, f"quantile_{qv}", seed).fit(X_tr, y_tr)
            preds_q[qv] = _inverse_target(m_q.predict(X_te), df_te["debit_t"].to_numpy(), "log")
        obs_te = df_te[target_cols[0]].to_numpy()
        cov80 = float(np.mean((obs_te >= preds_q[0.1][:, 0]) & (obs_te <= preds_q[0.9][:, 0])))
        return _evaluasi_dan_simpan_pred(
            exp, df_tr, df_va, df_te, None, preds_q[0.5], p90, p95, cfg, root, t0, seed,
            extra_hp={"cakupan_interval_80": round(cov80, 4)}, df_klim=df_klim,
        )

    # --- Alur Standar E01-E56, E64, E68-E70, E74, E83, E84, E86, E95 ---
    df_src = df_a_eff if jalur.upper().startswith("A") else df_b
    df_fitur, daftar_fitur, daftar_target = bangun_fitur_dan_target(
        df_src, set_fitur=set_fitur, jendela=jendela, cfg=cfg, api_decay_k=api_k,
        jalur=jalur, oracle_sigma=oracle_sigma, seed_oracle=seed,
        df_klim=df_klim, gpm_shift=(gpm_shift_def if pakai_p0 else None),
    )
    if set_fitur == "F9" and "muka_air_hilang" in df_fitur.columns:
        df_fitur = df_fitur[df_fitur["muka_air_hilang"] == 0].reset_index(drop=True)

    p_cfg = cfg["pembagian_data"]
    gap_hari = int(p_cfg["gap_hari"] if p_cfg["gap_hari"] is not None else max(jendela, 30))
    if pakai_p0:
        df_tr, df_va, df_te = bagi_tanggal_tetap(df_fitur, cfg)
    else:
        df_tr, df_va, df_te = bagi_kronologis_dengan_gap(
            df_fitur, float(p_cfg["rasio_latih"]), float(p_cfg["rasio_validasi"]), gap_hari
        )
    q_tr_all = df_tr["debit_t"].to_numpy()
    p90_latih, p95_latih = float(np.percentile(q_tr_all, 90)), float(np.percentile(q_tr_all, 95))

    X_tr, y_tr_raw = df_tr[daftar_fitur].to_numpy(), df_tr[daftar_target].to_numpy()
    X_va, y_va_raw = df_va[daftar_fitur].to_numpy(), df_va[daftar_target].to_numpy()
    X_te, y_te_raw = df_te[daftar_fitur].to_numpy(), df_te[daftar_target].to_numpy()
    q_tr_t, q_va_t, q_te_t = df_tr["debit_t"].to_numpy(), df_va["debit_t"].to_numpy(), df_te["debit_t"].to_numpy()

    y_tr = _transform_target(y_tr_raw, q_tr_t, target_tf, df_tr, horizon_list)
    y_va = _transform_target(y_va_raw, q_va_t, target_tf, df_va, horizon_list)
    w_tr = _hitung_bobot_sampel(q_tr_t, params.get("sample_weight_gamma"))

    y_pred_va: Optional[np.ndarray] = None
    nse_h1_seeds: List[float] = []
    seed_used: Any = seed

    if nama_model == "persistence":
        mdl = ModelPersistence().fit(X_tr, y_tr)
        y_pred_va = mdl.predict(X_va, q_va_t, len(horizon_list))
        y_pred_te = mdl.predict(X_te, q_te_t, len(horizon_list))
    elif nama_model == "klimatologi":
        mdl = ModelKlimatologi().fit(df_tr["tanggal"], y_tr_raw)
        y_pred_va = mdl.predict(df_va["tanggal"])
        y_pred_te = mdl.predict(df_te["tanggal"])
    elif nama_model in MODEL_NEURAL:
        seeds = cfg.get("seeds_neural", [42, 123, 2024])
        if int(exp.get("n_seeds", 0)) == 5:
            seeds = [42, 123, 2024, 777, 999]
        seed_used = seeds
        preds_te, preds_va = [], []
        for s in seeds:
            mdl_n = PembungkusNeural(nama_model, params, loss_name, cfg["pelatihan_neural"], seed=int(s))
            mdl_n.fit(X_tr, y_tr, X_va, y_va, sample_weight=w_tr)
            preds_va.append(_inverse_target(mdl_n.predict(X_va), q_va_t, target_tf, df_va, horizon_list))
            p_te = _inverse_target(mdl_n.predict(X_te), q_te_t, target_tf, df_te, horizon_list)
            preds_te.append(p_te)
            nse_h1_seeds.append(hitung_nse(y_te_raw[:, 0], p_te[:, 0]))
        y_pred_va = np.mean(preds_va, axis=0)
        y_pred_te = np.mean(preds_te, axis=0)
    else:
        scaler = StandardScaler()
        X_tr_in = scaler.fit_transform(X_tr) if nama_model == "ridge" else X_tr
        X_va_in = scaler.transform(X_va) if nama_model == "ridge" else X_va
        X_te_in = scaler.transform(X_te) if nama_model == "ridge" else X_te
        mdl = buat_model_tabular(nama_model, params, loss_name, seed=seed)
        if w_tr is not None and nama_model == "xgboost":
            mdl.fit(X_tr_in, y_tr, sample_weight=w_tr)
        else:
            mdl.fit(X_tr_in, y_tr)
        y_pred_va = _inverse_target(mdl.predict(X_va_in), q_va_t, target_tf, df_va, horizon_list)
        y_pred_te = _inverse_target(mdl.predict(X_te_in), q_te_t, target_tf, df_te, horizon_list)
        joblib.dump(
            {"model": mdl, "scaler": scaler if nama_model == "ridge" else None, "fitur": daftar_fitur, "exp": exp},
            folder_models / f"{exp_id}.joblib",
        )

    cv_nse_h1 = float("nan")
    if nama_model in {"ridge", "random_forest", "xgboost", "lightgbm"} and oracle_sigma is None:
        df_tv = pd.concat([df_tr, df_va], ignore_index=True)
        folds = buat_lipatan_expanding_cv(df_tv, int(p_cfg["cv_expanding_folds"]), gap_hari)
        fold_scores = []
        for f_tr, f_va in folds:
            m_cv = buat_model_tabular(nama_model, params, loss_name, seed)
            sc_cv = StandardScaler()
            Xf_tr = sc_cv.fit_transform(f_tr[daftar_fitur].to_numpy()) if nama_model == "ridge" else f_tr[daftar_fitur].to_numpy()
            Xf_va = sc_cv.transform(f_va[daftar_fitur].to_numpy()) if nama_model == "ridge" else f_va[daftar_fitur].to_numpy()
            yf_tr = _transform_target(f_tr[daftar_target].to_numpy(), f_tr["debit_t"].to_numpy(), target_tf, f_tr, horizon_list)
            m_cv.fit(Xf_tr, yf_tr)
            p_cv = _inverse_target(m_cv.predict(Xf_va), f_va["debit_t"].to_numpy(), target_tf, f_va, horizon_list)
            fold_scores.append(hitung_nse(f_va[daftar_target[0]].to_numpy(), p_cv[:, 0]))
        if fold_scores:
            cv_nse_h1 = float(np.nanmean(fold_scores))

    return _evaluasi_dan_simpan_pred(
        exp, df_tr, df_va, df_te, y_pred_va, y_pred_te, p90_latih, p95_latih,
        cfg, root, t0, seed_used, cv_nse=cv_nse_h1,
        neural_std=float(np.std(nse_h1_seeds)) if nse_h1_seeds else float("nan"),
        df_klim=df_klim,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Orkestrasi eksperimen prediksi debit Citarum-Nanjung.")
    parser.add_argument("--config", default=str(PROYEK_ROOT / "config.yaml"), help="Path ke config.yaml")
    parser.add_argument("--experiments", default=str(PROYEK_ROOT / "experiments.yaml"), help="Path ke experiments.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Hanya cetak daftar eksperimen tanpa training")
    parser.add_argument("--prioritas", type=int, choices=[1, 2], default=None, help="Jalankan hanya eksperimen dengan prioritas 1 atau 2")
    parser.add_argument("--ulang", action="store_true", help="Jalankan ulang semua eksperimen dan timpa hasil lama")
    args = parser.parse_args()

    cfg = muat_konfigurasi(args.config)
    daftar_exp = muat_eksperimen(args.experiments)
    if args.prioritas is not None:
        daftar_exp = [e for e in daftar_exp if int(e.get("prioritas", 0)) == args.prioritas]

    if args.dry_run:
        cetak_dry_run(daftar_exp, cfg, prioritas=args.prioritas)
        return

    root = PROYEK_ROOT
    df_a, df_b = proses_dan_simpan_data(cfg, root_proyek=root)
    df_a_p0, _ = bangun_jalur_a_p0(cfg, root_proyek=root)
    df_klim, k_resesi = hitung_dan_simpan_klimatologi_p3(cfg, root_proyek=root)

    out_csv = root / cfg["paths"]["file_hasil_eksperimen"]
    out_xlsx = root / cfg["paths"]["file_hasil_eksperimen_xlsx"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    semua_hasil: List[Dict[str, Any]] = []
    id_selesai: set[str] = set()
    if out_csv.exists() and not args.ulang:
        df_prev = pd.read_csv(out_csv)
        if "id" in df_prev.columns and len(df_prev) > 0:
            semua_hasil = df_prev.to_dict("records")
            id_selesai = set(df_prev["id"].astype(str))
            print(f"[RESUME] Ditemukan {len(id_selesai)} eksperimen selesai di {out_csv}. Melanjutkan sisanya...")

    for idx, exp in enumerate(daftar_exp, start=1):
        if str(exp["id"]) in id_selesai:
            print(f"[{idx}/{len(daftar_exp)}] [SKIP] {exp['id']} sudah selesai sebelumnya.")
            continue
        print(f"[{idx}/{len(daftar_exp)}] Menjalankan {exp['id']} ({exp['model']} | {exp['set_fitur']} | w={exp['jendela']})...")
        res = jalankan_satu_eksperimen(exp, df_a, df_b, cfg, root, df_a_p0=df_a_p0, df_klim=df_klim, k_resesi=k_resesi)
        semua_hasil.append(res)
        id_selesai.add(str(exp["id"]))
        _simpan_hasil_csv_dan_xlsx(semua_hasil, out_csv, out_xlsx)
        print(f"    -> Selesai dalam {res['durasi_detik']}s | NSE_h1={res.get('NSE_h1', float('nan')):.4f} | RMSE_h1={res.get('RMSE_h1', float('nan')):.2f}")

    print(f"\nSeluruh hasil eksperimen disimpan ke: {out_csv} dan {out_xlsx}")


if __name__ == "__main__":
    main()
