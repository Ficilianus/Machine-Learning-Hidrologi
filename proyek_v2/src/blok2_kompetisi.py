"""
Eksekutor Blok 2 — Kompetisi 22 Model x 3 Target x FS1/FS2 (EXP_part43..174) + FS3 (Linear/Boosting)
====================================================================================================
Ketentuan ketat:
1. Skenario A (utama, terbit 18:00 WIB hari t) & Skenario B (pembanding, terbit 07:00 WIB hari t+1).
2. FS1 = F2 kausal DAS + h_musim; FS2 = FS1 + j_spasial; FS3 = FS2 + g_antecedent (linear/boosting).
3. Pemilihan hiperparameter strictly NESTED di dalam tiap fold luar (split kronologis 82/18 + gap 3 hari).
4. Tiap model neural dilatih pada 5 seed [42, 123, 2024, 777, 999]; laporkan mean & SD antar-seed & antar-fold.
5. Catat SEMUA trial ke `results/trials.csv`, kurva latih ke `results/history/`, prediksi OOF ke `results/pred/`,
   dan periksa peringatan hash ganda di akhir.
6. Resumable per exp_id (bila sudah SELESAI & file OOF A/B lengkap, lewati).
7. Berhenti setelah Blok 2. Blok 2 tidak menyentuh holdout baru; uji lama dicatat sebagai referensi terkontaminasi.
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
from sklearn.preprocessing import StandardScaler

ROOT_V2 = Path(__file__).resolve().parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.data_pipeline import (
    ambil_uji_lama,
    bangun_fitur_f2_kausal,
    buat_4fold_rolling_origin,
    hash_array,
    hash_dataframe,
    hitung_api_kausal,
)
from src.langkah2_3_blok1_das import _bootstrap_delta_dan_p, muat_data_dengan_hujan_das
from src.metrics import evaluasi_horizon, hitung_nse
from src.models_blok2 import (
    ALL_22_MODELS,
    DEVICE,
    FS3_ELIGIBLE_MODELS,
    NEURAL_SEQ_MODELS,
    NEURAL_TABULAR_MODELS,
    TABULAR_MODELS,
    buat_model_neural,
    buat_model_tabular,
    get_hp_grid,
    latih_neural_gpu,
)
from src.registry import _git_commit_short, perbarui_baris_registry, tambah_atau_perbarui_baris_registry

TCOLS = ["Q_t+1", "Q_t+2", "Q_t+3"]
SEEDS_5 = [42, 123, 2024, 777, 999]
SEQ_LEN = 14


def bangun_fitur_fs(df_h: pd.DataFrame, fs_name: str, jendela: int = 7) -> Tuple[pd.DataFrame, List[str]]:
    """
    FS1 = F2 kausal DAS + h_musim (sin_doy, cos_doy, ind_musim_hujan)
    FS2 = FS1 + j_spasial (fitur spasial & sub-harian poligon DAS)
    FS3 = FS2 + g_antecedent (API 0.80/0.90/0.95, P_sum_5, Q_min_7, Q_max_7, Q_resesi)
    """
    df_base, feats = bangun_fitur_f2_kausal(df_h, jendela=jendela, gpm_shift=0, pakai_hujan=True)
    df = df_base.copy()
    feats_out = list(feats)

    # h_musim (wajib di FS1, FS2, FS3)
    tgl = pd.to_datetime(df["tanggal"])
    doy = tgl.dt.dayofyear.to_numpy(dtype=float)
    df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)
    df["ind_musim_hujan"] = tgl.dt.month.isin([11, 12, 1, 2, 3, 4]).astype(float)
    feats_out.extend(["sin_doy", "cos_doy", "ind_musim_hujan"])

    p_eff = df_h["hujan_ffill"]
    df_aux = pd.DataFrame({
        "tanggal": df_h["tanggal"],
        "sp_frac_wet_0": df_h["sp_frac_wet"],
        "sp_hulu_0": df_h["sp_hulu"],
        "sp_tengah_0": df_h["sp_tengah"],
        "sp_hilir_0": df_h["sp_hilir"],
        "sp_hulu_1": df_h["sp_hulu"].shift(1),
        "sp_max_1h_0": df_h["sp_max_1h"],
        "sp_max_3h_0": df_h["sp_max_3h"],
        "sp_max_6h_0": df_h["sp_max_6h"],
        "sp_durasi_jam_0": df_h["sp_durasi_jam"],
        "sp_rasio_puncak3h": df_h["sp_max_3h"] / np.maximum(p_eff, 1.0),
        "API_080": hitung_api_kausal(p_eff, 0.80),
        "API_090": hitung_api_kausal(p_eff, 0.90),
        "API_095": hitung_api_kausal(p_eff, 0.95),
        "P_sum_5": p_eff.rolling(5, min_periods=5).sum(),
        "Q_min_7": df_h["debit_ffill"].rolling(7, min_periods=7).min(),
        "Q_max_7": df_h["debit_ffill"].rolling(7, min_periods=7).max(),
        "Q_resesi": df_h["debit_ffill"] / np.maximum(df_h["debit_ffill"].shift(1), 1e-6),
    })
    df = pd.merge(df, df_aux, on="tanggal", how="left")

    if fs_name in ("FS2", "FS3"):
        feats_out.extend([
            "sp_frac_wet_0", "sp_hulu_0", "sp_tengah_0", "sp_hilir_0", "sp_hulu_1",
            "sp_max_1h_0", "sp_max_3h_0", "sp_max_6h_0", "sp_durasi_jam_0", "sp_rasio_puncak3h",
        ])
    if fs_name == "FS3":
        feats_out.extend(["API_080", "API_090", "API_095", "P_sum_5", "Q_min_7", "Q_max_7", "Q_resesi"])

    wajib = feats_out + ["debit_t", "Q_t+1", "Q_t+2", "Q_t+3"]
    df_clean = df.dropna(subset=wajib).reset_index(drop=True)
    return df_clean, feats_out


def bangun_sekuens_3d(df_h: pd.DataFrame, fs_name: str, seq_len: int = SEQ_LEN) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Membangun tensor sekuens 3D kausal (N, seq_len, C) untuk 11 arsitektur neural sekuens.
    FS1: 6 kanal [Q, P, Pmax, sin_doy, cos_doy, ind_musim]
    FS2: 12 kanal (+ sp_hulu, sp_tengah, sp_hilir, sp_frac_wet, sp_max_3h, sp_durasi_jam)
    """
    d = df_h.copy().reset_index(drop=True)
    tgl = pd.to_datetime(d["tanggal"])
    doy = tgl.dt.dayofyear.to_numpy(dtype=float)
    d["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    d["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)
    d["ind_musim"] = tgl.dt.month.isin([11, 12, 1, 2, 3, 4]).astype(float)

    ch_cols = ["debit_ffill", "hujan_ffill", "hujan_max_sel_ffill", "sin_doy", "cos_doy", "ind_musim"]
    if fs_name in ("FS2", "FS3"):
        ch_cols.extend(["sp_hulu", "sp_tengah", "sp_hilir", "sp_frac_wet", "sp_max_3h", "sp_durasi_jam"])

    mat = d[ch_cols].to_numpy(dtype=np.float32)
    q_tgt = d["debit_target"].to_numpy(dtype=np.float64)
    q_cur = d["debit_ffill"].to_numpy(dtype=np.float64)
    dates = d["tanggal"].to_numpy()

    X_list, rows = [], []
    n = len(d)
    for t in range(seq_len - 1, n - 3):
        win = mat[t - seq_len + 1:t + 1]
        y1, y2, y3 = q_tgt[t + 1], q_tgt[t + 2], q_tgt[t + 3]
        if np.isnan(win).any() or np.isnan(q_cur[t]) or np.isnan(y1) or np.isnan(y2) or np.isnan(y3):
            continue
        X_list.append(win)
        rows.append({"tanggal": dates[t], "debit_t": q_cur[t], "Q_t+1": y1, "Q_t+2": y2, "Q_t+3": y3})

    return np.asarray(X_list, dtype=np.float32), pd.DataFrame(rows)


def _encode_target(y_raw: np.ndarray, q_cur: np.ndarray, target_name: str) -> np.ndarray:
    q_col = np.maximum(q_cur.reshape(-1, 1), 1e-6)
    if target_name == "log_rasio":
        return np.log(np.maximum(y_raw, 1e-6) / q_col)
    if target_name == "dQ":
        return y_raw - q_col
    if target_name == "log_Q":
        return np.log1p(np.maximum(y_raw, 0.0))
    raise ValueError(f"Target tidak dikenal: {target_name}")


def _decode_target(pred_t: np.ndarray, q_cur: np.ndarray, target_name: str) -> np.ndarray:
    q_col = np.maximum(q_cur.reshape(-1, 1), 1e-6)
    if target_name == "log_rasio":
        return np.maximum(q_col * np.exp(np.clip(pred_t, -5.0, 5.0)), 0.0)
    if target_name == "dQ":
        return np.maximum(q_col + pred_t, 0.0)
    if target_name == "log_Q":
        return np.maximum(np.expm1(np.clip(pred_t, -2.0, 10.0)), 0.0)
    raise ValueError(f"Target tidak dikenal: {target_name}")


def _split_inner_kronologis(n: int, gap: int = 3, frac_train: float = 0.82) -> Tuple[np.ndarray, np.ndarray]:
    cut = int(n * frac_train)
    idx_tr = np.arange(0, max(10, cut - gap))
    idx_va = np.arange(cut, n)
    return idx_tr, idx_va


def _append_trials(trials_path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    df_t = pd.DataFrame(rows)
    df_t.to_csv(trials_path, mode="a", header=not trials_path.exists(), index=False)


def jalankan_satu_eksperimen_skenario(
    exp_id: str,
    model_name: str,
    fs_name: str,
    target_name: str,
    skenario: str,
    df_tab: pd.DataFrame,
    feats_tab: List[str],
    X_seq_all: np.ndarray | None,
    df_seq_meta: pd.DataFrame | None,
    cfg: Dict[str, Any],
    root_v2: Path,
    trials_path: Path,
) -> Dict[str, Any]:
    """Menjalankan nested 4-fold rolling-origin CV + refit uji lama untuk 1 (exp_id, skenario)."""
    is_tabular = model_name in TABULAR_MODELS
    is_seq = model_name in NEURAL_SEQ_MODELS
    hp_grid = get_hp_grid(model_name)

    if is_seq:
        assert X_seq_all is not None and df_seq_meta is not None
        df_meta = df_seq_meta
        folds = buat_4fold_rolling_origin(df_meta, cfg)
        tr_u_df, te_u_df = ambil_uji_lama(df_meta, cfg)
    else:
        df_meta = df_tab
        folds = buat_4fold_rolling_origin(df_meta, cfg)
        tr_u_df, te_u_df = ambil_uji_lama(df_meta, cfg)

    # Peta cepat tanggal -> posisi baris pada df_meta
    pos_map = {t: i for i, t in enumerate(df_meta["tanggal"].values)}

    def _get_X(sub_df: pd.DataFrame) -> np.ndarray:
        if is_seq:
            idxs = [pos_map[t] for t in sub_df["tanggal"].values]
            return X_seq_all[idxs]
        return sub_df[feats_tab].to_numpy(dtype=np.float32)

    def _scale_X(Xtr: np.ndarray, Xte: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        sc = StandardScaler()
        if Xtr.ndim == 3:
            b1, w, c = Xtr.shape
            b2 = Xte.shape[0]
            Xtr_s = sc.fit_transform(Xtr.reshape(-1, c)).reshape(b1, w, c)
            Xte_s = sc.transform(Xte.reshape(-1, c)).reshape(b2, w, c)
            return Xtr_s, Xte_s
        return sc.fit_transform(Xtr), sc.transform(Xte)

    def _fit_eval_hp_tabular(hp: Dict[str, Any], Xtr, qtr, ytr_raw, Xva, qva, yva_raw) -> Tuple[np.ndarray, float]:
        need_scale = model_name in ("Ridge", "ElasticNet", "SVR-RBF", "KNN")
        Xtr_u, Xva_u = _scale_X(Xtr, Xva) if need_scale else (Xtr, Xva)
        ytr_t = _encode_target(ytr_raw, qtr, target_name)
        mdl = buat_model_tabular(model_name, hp, seed=42)
        mdl.fit(Xtr_u, ytr_t)
        p_t = mdl.predict(Xva_u)
        p_m3 = _decode_target(p_t, qva, target_name)
        return p_m3, hitung_nse(yva_raw[:, 0], p_m3[:, 0])

    def _fit_pred_neural_single(hp: Dict[str, Any], Xtr_s, qtr, ytr_raw, Xva_s, qva, yva_raw, Xeval_s, qeval, seed: int, hist_csv: Path | None) -> np.ndarray:
        ytr_t = _encode_target(ytr_raw, qtr, target_name)
        yva_t = _encode_target(yva_raw, qva, target_name)
        in_dim = Xtr_s.shape[-1]
        seq_l = Xtr_s.shape[1] if Xtr_s.ndim == 3 else 1
        net = buat_model_neural(model_name, in_dim, seq_l, hp)
        net, _ = latih_neural_gpu(
            net, Xtr_s, ytr_t, Xva_s, yva_t,
            lr=float(hp["lr"]), seed=seed, max_epochs=50, patience=9, batch_size=128, history_csv=hist_csv,
        )
        with torch.no_grad():
            p_t = net(torch.tensor(Xeval_s, dtype=torch.float32, device=DEVICE)).cpu().numpy()
        return _decode_target(p_t, qeval, target_name)

    oof_dfs = []
    fold_nses: Dict[int, List[float]] = {1: [], 2: [], 3: []}
    seed_oof_h1: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {s: [] for s in SEEDS_5}
    trial_rows: List[Dict[str, Any]] = []
    chosen_hps: List[Dict[str, Any]] = []

    for fid, ftr, fva in folds:
        X_tr_all = _get_X(ftr)
        q_tr_all = ftr["debit_t"].to_numpy()
        y_tr_all = ftr[TCOLS].to_numpy()
        X_va_out = _get_X(fva)
        q_va_out = fva["debit_t"].to_numpy()
        y_va_out = fva[TCOLS].to_numpy()

        idx_in_tr, idx_in_va = _split_inner_kronologis(len(ftr), gap=3, frac_train=0.82)
        X_in_tr, q_in_tr, y_in_tr = X_tr_all[idx_in_tr], q_tr_all[idx_in_tr], y_tr_all[idx_in_tr]
        X_in_va, q_in_va, y_in_va = X_tr_all[idx_in_va], q_tr_all[idx_in_va], y_tr_all[idx_in_va]

        # Nested inner HP selection
        best_hp, best_in_nse = hp_grid[0], -1e9
        if is_tabular:
            for ti, hp in enumerate(hp_grid):
                _, in_nse = _fit_eval_hp_tabular(hp, X_in_tr, q_in_tr, y_in_tr, X_in_va, q_in_va, y_in_va)
                trial_rows.append({
                    "exp_id": exp_id, "skenario": skenario, "model": model_name, "fitur": fs_name,
                    "target": target_name, "fold": fid, "trial_idx": ti, "hp_json": json.dumps(hp),
                    "inner_val_NSE_h1": round(in_nse, 5),
                })
                if in_nse > best_in_nse:
                    best_in_nse, best_hp = in_nse, hp
            chosen_hps.append(best_hp)
            # Refit pada seluruh ftr lalu prediksi fva
            pv, _ = _fit_eval_hp_tabular(best_hp, X_tr_all, q_tr_all, y_tr_all, X_va_out, q_va_out, y_va_out)
        else:
            X_in_tr_s, X_in_va_s = _scale_X(X_in_tr, X_in_va)
            for ti, hp in enumerate(hp_grid):
                p_in = _fit_pred_neural_single(hp, X_in_tr_s, q_in_tr, y_in_tr, X_in_va_s, q_in_va, y_in_va, X_in_va_s, q_in_va, seed=42, hist_csv=None)
                in_nse = hitung_nse(y_in_va[:, 0], p_in[:, 0])
                trial_rows.append({
                    "exp_id": exp_id, "skenario": skenario, "model": model_name, "fitur": fs_name,
                    "target": target_name, "fold": fid, "trial_idx": ti, "hp_json": json.dumps(hp),
                    "inner_val_NSE_h1": round(in_nse, 5),
                })
                if in_nse > best_in_nse:
                    best_in_nse, best_hp = in_nse, hp
            chosen_hps.append(best_hp)

            # Latih 5 seed pada best_hp (early stopping pakai inner split ftr -> prediksi fva)
            sc_f = StandardScaler()
            if X_tr_all.ndim == 3:
                c = X_tr_all.shape[-1]
                sc_f.fit(X_in_tr.reshape(-1, c))
                X1_s = sc_f.transform(X_in_tr.reshape(-1, c)).reshape(X_in_tr.shape)
                X2_s = sc_f.transform(X_in_va.reshape(-1, c)).reshape(X_in_va.shape)
                X3_s = sc_f.transform(X_va_out.reshape(-1, c)).reshape(X_va_out.shape)
            else:
                X1_s = sc_f.fit_transform(X_in_tr)
                X2_s = sc_f.transform(X_in_va)
                X3_s = sc_f.transform(X_va_out)

            preds_5 = []
            for s in SEEDS_5:
                # Simpan kurva latih untuk fold 4 seed 42 (dan semua fold pada skenario A seed 42)
                h_csv = (root_v2 / "results" / "history" / f"{exp_id}_{skenario}_f{fid}_s{s}.csv") if (s == 42 and fid == 4) else None
                ps = _fit_pred_neural_single(best_hp, X1_s, q_in_tr, y_in_tr, X2_s, q_in_va, y_in_va, X3_s, q_va_out, seed=s, hist_csv=h_csv)
                preds_5.append(ps)
                seed_oof_h1[s].append((y_va_out[:, 0], ps[:, 0]))
            pv = np.mean(preds_5, axis=0)

        for j, h in enumerate((1, 2, 3)):
            fold_nses[h].append(hitung_nse(y_va_out[:, j], pv[:, j]))
        oof_dfs.append(pd.DataFrame({
            "tanggal": fva["tanggal"].values,
            "obs_h1": y_va_out[:, 0], "pred_h1": pv[:, 0],
            "obs_h2": y_va_out[:, 1], "pred_h2": pv[:, 1],
            "obs_h3": y_va_out[:, 2], "pred_h3": pv[:, 2],
        }))

    _append_trials(trials_path, trial_rows)
    df_oof = pd.concat(oof_dfs, ignore_index=True)

    # Hitung mean & SD antar-seed (khusus model neural 5 seed)
    seed_mean_sd = ""
    if not is_tabular:
        s_nses = []
        for s in SEEDS_5:
            ys = np.concatenate([a for a, _ in seed_oof_h1[s]])
            ps = np.concatenate([b for _, b in seed_oof_h1[s]])
            s_nses.append(hitung_nse(ys, ps))
        seed_mean_sd = f"{np.mean(s_nses):.4f} +- {np.std(s_nses):.4f}"

    # Refit untuk uji lama (referensi terkontaminasi seleksi) memakai HP paling sering dipilih di CV
    hp_final = max(chosen_hps, key=lambda h: chosen_hps.count(h))
    X_u_tr, q_u_tr, y_u_tr = _get_X(tr_u_df), tr_u_df["debit_t"].to_numpy(), tr_u_df[TCOLS].to_numpy()
    X_u_te, q_u_te, y_u_te = _get_X(te_u_df), te_u_df["debit_t"].to_numpy(), te_u_df[TCOLS].to_numpy()
    if is_tabular:
        p_te, _ = _fit_eval_hp_tabular(hp_final, X_u_tr, q_u_tr, y_u_tr, X_u_te, q_u_te, y_u_te)
    else:
        idx_u1, idx_u2 = _split_inner_kronologis(len(tr_u_df), gap=3, frac_train=0.85)
        sc_u = StandardScaler()
        if X_u_tr.ndim == 3:
            c = X_u_tr.shape[-1]
            sc_u.fit(X_u_tr[idx_u1].reshape(-1, c))
            Xu1 = sc_u.transform(X_u_tr[idx_u1].reshape(-1, c)).reshape(X_u_tr[idx_u1].shape)
            Xu2 = sc_u.transform(X_u_tr[idx_u2].reshape(-1, c)).reshape(X_u_tr[idx_u2].shape)
            Xute = sc_u.transform(X_u_te.reshape(-1, c)).reshape(X_u_te.shape)
        else:
            Xu1 = sc_u.fit_transform(X_u_tr[idx_u1])
            Xu2 = sc_u.transform(X_u_tr[idx_u2])
            Xute = sc_u.transform(X_u_te)
        p_te = np.mean([
            _fit_pred_neural_single(hp_final, Xu1, q_u_tr[idx_u1], y_u_tr[idx_u1], Xu2, q_u_tr[idx_u2], y_u_tr[idx_u2], Xute, q_u_te, seed=s, hist_csv=None)
            for s in SEEDS_5
        ], axis=0)

    p90 = float(np.percentile(q_u_tr, 90))
    m_uji = [evaluasi_horizon(y_u_te[:, j], p_te[:, j], q_u_te, p90) for j in range(3)]

    # Simpan OOF parquet
    oof_path = root_v2 / "results" / "pred" / f"{exp_id}_oof_{skenario}.parquet"
    df_oof.to_parquet(oof_path, index=False)

    return {
        "cv_h1_mean": float(np.mean(fold_nses[1])),
        "cv_h1_std": float(np.std(fold_nses[1])),
        "cv_h2_mean": float(np.mean(fold_nses[2])),
        "cv_h2_std": float(np.std(fold_nses[2])),
        "cv_h3_mean": float(np.mean(fold_nses[3])),
        "cv_h3_std": float(np.std(fold_nses[3])),
        "oof_h1_nse": float(hitung_nse(df_oof["obs_h1"].to_numpy(), df_oof["pred_h1"].to_numpy())),
        "seed_5_mean_std": seed_mean_sd,
        "hp_final": hp_final,
        "n_trials": len(trial_rows),
        "m_uji": m_uji,
        "hash_pred_oof": hash_array(df_oof[["pred_h1", "pred_h2", "pred_h3"]].to_numpy()),
        "n_train_u": len(tr_u_df),
        "n_test_u": len(te_u_df),
    }


def main() -> None:
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    git_c = _git_commit_short(ROOT_V2.parent)
    trials_path = ROOT_V2 / "results" / "trials.csv"
    (ROOT_V2 / "results" / "pred").mkdir(parents=True, exist_ok=True)
    (ROOT_V2 / "results" / "history").mkdir(parents=True, exist_ok=True)

    print(f"=== BLOK 2 KOMPETISI (22 MODEL x 3 TARGET x FS1/FS2 + FS3) | DEVICE={DEVICE} ===", flush=True)

    # Siapkan data untuk Skenario A & B sekali saja
    cache_tab: Dict[Tuple[str, str], Tuple[pd.DataFrame, List[str]]] = {}
    cache_seq: Dict[Tuple[str, str], Tuple[np.ndarray, pd.DataFrame]] = {}
    h_data_A = ""
    for sk in ("A", "B"):
        df_h = muat_data_dengan_hujan_das(cfg, skenario=sk, include_pda_2014=False)
        if sk == "A":
            h_data_A = hash_dataframe(df_h)
        for fs in ("FS1", "FS2", "FS3"):
            cache_tab[(sk, fs)] = bangun_fitur_fs(df_h, fs, jendela=7)
        for fs in ("FS1", "FS2"):
            cache_seq[(sk, fs)] = bangun_sekuens_3d(df_h, fs, seq_len=SEQ_LEN)

    # Bangun daftar eksperimen: EXP_part43..174 (132) + EXP_part_FS3_01..15 (15) = 147 eksperimen
    exp_list: List[Tuple[str, str, str, str, bool]] = []
    idx = 43
    for mdl in ALL_22_MODELS:
        for tgt in ("log_rasio", "dQ", "log_Q"):
            for fs in ("FS1", "FS2"):
                eid = f"EXP_part{idx:02d}" if idx < 100 else f"EXP_part{idx}"
                exp_list.append((eid, mdl, fs, tgt, False))
                idx += 1
    fs3_idx = 1
    for mdl in FS3_ELIGIBLE_MODELS:
        for tgt in ("log_rasio", "dQ", "log_Q"):
            eid = f"EXP_part_FS3_{fs3_idx:02d}"
            exp_list.append((eid, mdl, "FS3", tgt, True))
            fs3_idx += 1

    # Cek status resume dari registry
    reg_df = pd.read_csv(ROOT_V2 / "results" / "registry.csv", dtype=str).fillna("")
    done_set = set(reg_df.loc[reg_df["status"] == "SELESAI", "exp_id"])

    summary_rows: List[Dict[str, Any]] = []
    total_trials_run = 0
    t_start_all = time.time()

    for pos_i, (eid, mdl, fs, tgt, is_fs3) in enumerate(exp_list, start=1):
        oof_a_p = ROOT_V2 / "results" / "pred" / f"{eid}_oof_A.parquet"
        oof_b_p = ROOT_V2 / "results" / "pred" / f"{eid}_oof_B.parquet"
        if eid in done_set and oof_a_p.exists() and oof_b_p.exists():
            # Muat ringkasan dari registry agar tetap masuk tabel ranking akhir
            rr = reg_df[reg_df["exp_id"] == eid].iloc[0]
            hp_d = json.loads(rr["hyperparameter_terbaik"]) if rr["hyperparameter_terbaik"].startswith("{") else {}
            summary_rows.append({
                "exp_id": eid, "model": mdl, "fitur": fs, "target": tgt,
                "cv_A_h1_mean": float(rr["cv_NSE_h1_mean_std"].split("+-")[0]),
                "cv_A_h1_str": rr["cv_NSE_h1_mean_std"],
                "cv_B_h1_str": hp_d.get("Skenario_B_cv_h1", ""),
                "cv_B_h1_mean": float(hp_d.get("Skenario_B_cv_h1", "0 +- 0").split("+-")[0]),
                "seed_5_A": hp_d.get("seed_5_mean_std_A", ""),
                "seed_5_B": hp_d.get("seed_5_mean_std_B", ""),
                "hash_A": rr["hash_prediksi"],
            })
            continue

        t0 = time.time()
        res_sk: Dict[str, Dict[str, Any]] = {}
        for sk in ("A", "B"):
            df_tab, feats_tab = cache_tab[(sk, fs)]
            X_seq, df_seq_m = cache_seq[(sk, fs)] if (mdl in NEURAL_SEQ_MODELS) else (None, None)
            res_sk[sk] = jalankan_satu_eksperimen_skenario(
                eid, mdl, fs, tgt, sk, df_tab, feats_tab, X_seq, df_seq_m, cfg, ROOT_V2, trials_path
            )
            total_trials_run += res_sk[sk]["n_trials"]

        rA, rB = res_sk["A"], res_sk["B"]
        cv_A_h1 = f"{rA['cv_h1_mean']:.4f} +- {rA['cv_h1_std']:.4f}"
        cv_A_h2 = f"{rA['cv_h2_mean']:.4f} +- {rA['cv_h2_std']:.4f}"
        cv_A_h3 = f"{rA['cv_h3_mean']:.4f} +- {rA['cv_h3_std']:.4f}"
        cv_B_h1 = f"{rB['cv_h1_mean']:.4f} +- {rB['cv_h1_std']:.4f}"
        cv_B_h2 = f"{rB['cv_h2_mean']:.4f} +- {rB['cv_h2_std']:.4f}"
        cv_B_h3 = f"{rB['cv_h3_mean']:.4f} +- {rB['cv_h3_std']:.4f}"

        hp_meta = {
            "hp_A": rA["hp_final"], "hp_B": rB["hp_final"],
            "Skenario_B_cv_h1": cv_B_h1, "Skenario_B_cv_h2": cv_B_h2, "Skenario_B_cv_h3": cv_B_h3,
            "seed_5_mean_std_A": rA["seed_5_mean_std"], "seed_5_mean_std_B": rB["seed_5_mean_std"],
            "n_trials_A_plus_B": rA["n_trials"] + rB["n_trials"],
            "status_cv": "terseleksi (nested inner CV)",
        }
        row_upd = {
            "exp_id": eid, "blok": "Blok 2 (FS3)" if is_fs3 else "Blok 2", "status": "SELESAI",
            "model": mdl, "fitur": fs, "target": tgt, "loss": "mse",
            "window": str(SEQ_LEN) if mdl in NEURAL_SEQ_MODELS else "7",
            "waktu_terbit_prediksi": "18:00 WIB hari t (Skenario A utama); pembanding 07:00 WIB t+1 (Skenario B)",
            "hyperparameter_terbaik": json.dumps(hp_meta, ensure_ascii=False),
            "n_train": rA["n_train_u"], "n_val": 0, "n_test": rA["n_test_u"],
            "cv_NSE_h1_mean_std": cv_A_h1, "cv_NSE_h2_mean_std": cv_A_h2, "cv_NSE_h3_mean_std": cv_A_h3,
            "uji_lama_NSE_h1": f"{rA['m_uji'][0]['NSE']:.4f}",
            "uji_lama_NSE_h2": f"{rA['m_uji'][1]['NSE']:.4f}",
            "uji_lama_NSE_h3": f"{rA['m_uji'][2]['NSE']:.4f}",
            "uji_lama_KGE_h1": f"{rA['m_uji'][0]['KGE']:.4f}",
            "uji_lama_RMSE_h1": f"{rA['m_uji'][0]['RMSE']:.2f}",
            "uji_lama_PBIAS_h1": f"{rA['m_uji'][0]['PBIAS']:.2f}",
            "uji_lama_PI_h1": f"{rA['m_uji'][0]['PI']:.4f}",
            "durasi_detik": round(time.time() - t0, 2),
            "hash_data": h_data_A, "hash_prediksi": rA["hash_pred_oof"], "git_commit": git_c,
            "catatan": f"Blok 2 nested CV terseleksi | A(18WIB)={cv_A_h1} | B(07WIB)={cv_B_h1}" + (f" | 5seedA={rA['seed_5_mean_std']}" if rA["seed_5_mean_std"] else ""),
        }
        if is_fs3:
            tambah_atau_perbarui_baris_registry(ROOT_V2, row_upd)
        else:
            perbarui_baris_registry(ROOT_V2, eid, row_upd)

        summary_rows.append({
            "exp_id": eid, "model": mdl, "fitur": fs, "target": tgt,
            "cv_A_h1_mean": rA["cv_h1_mean"], "cv_A_h1_str": cv_A_h1,
            "cv_B_h1_mean": rB["cv_h1_mean"], "cv_B_h1_str": cv_B_h1,
            "seed_5_A": rA["seed_5_mean_std"], "seed_5_B": rB["seed_5_mean_std"],
            "hash_A": rA["hash_pred_oof"],
        })
        elapsed_m = (time.time() - t_start_all) / 60.0
        print(
            f"[{pos_i:3d}/{len(exp_list)}] {eid:<15} {mdl:<14} {fs} {tgt:<9} | "
            f"A={cv_A_h1} | B={cv_B_h1} | {time.time()-t0:.1f}s (tot {elapsed_m:.1f}m)",
            flush=True,
        )

    # ==========================================================================
    # ANALISIS AKHIR BLOK 2: Top 10, CI vs Ridge & LSTM baseline, Model <= Ridge, Hash Ganda
    # ==========================================================================
    df_sum = pd.DataFrame(summary_rows).sort_values("cv_A_h1_mean", ascending=False).reset_index(drop=True)
    # Cek hash ganda
    dup_hashes = df_sum[df_sum.duplicated("hash_A", keep=False)][["exp_id", "model", "fitur", "target", "hash_A"]].to_dict(orient="records")

    # Ambil baseline Ridge (EXP_part43: Ridge FS1 log_rasio) & LSTM (EXP_part103: LSTM FS1 log_rasio) untuk perbandingan CI
    ridge_base_id = "EXP_part43"
    lstm_base_id = "EXP_part103"
    oof_ridge_A = pd.read_parquet(ROOT_V2 / "results" / "pred" / f"{ridge_base_id}_oof_A.parquet")
    oof_ridge_B = pd.read_parquet(ROOT_V2 / "results" / "pred" / f"{ridge_base_id}_oof_B.parquet")
    oof_lstm_A = pd.read_parquet(ROOT_V2 / "results" / "pred" / f"{lstm_base_id}_oof_A.parquet")
    oof_lstm_B = pd.read_parquet(ROOT_V2 / "results" / "pred" / f"{lstm_base_id}_oof_B.parquet")

    top10_out = []
    for _, r in df_sum.head(10).iterrows():
        eid = r["exp_id"]
        oA = pd.read_parquet(ROOT_V2 / "results" / "pred" / f"{eid}_oof_A.parquet")
        oB = pd.read_parquet(ROOT_V2 / "results" / "pred" / f"{eid}_oof_B.parquet")
        m_rA = pd.merge(oA[["tanggal", "obs_h1", "pred_h1"]], oof_ridge_A[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_ref"))
        m_lA = pd.merge(oA[["tanggal", "obs_h1", "pred_h1"]], oof_lstm_A[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_ref"))
        m_rB = pd.merge(oB[["tanggal", "obs_h1", "pred_h1"]], oof_ridge_B[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_ref"))
        m_lB = pd.merge(oB[["tanggal", "obs_h1", "pred_h1"]], oof_lstm_B[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_ref"))
        top10_out.append({
            "exp_id": eid, "model": r["model"], "fitur": r["fitur"], "target": r["target"],
            "cv_A_terseleksi": r["cv_A_h1_str"], "cv_B_terseleksi": r["cv_B_h1_str"],
            "seed_5_A": r["seed_5_A"], "seed_5_B": r["seed_5_B"],
            "dNSE_A_vs_Ridge": _bootstrap_delta_dan_p(m_rA, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42),
            "dNSE_A_vs_LSTM": _bootstrap_delta_dan_p(m_lA, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42),
            "dNSE_B_vs_Ridge": _bootstrap_delta_dan_p(m_rB, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42),
            "dNSE_B_vs_LSTM": _bootstrap_delta_dan_p(m_lB, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42),
        })

    # Per-keluarga model (konfigurasi terbaik tiap 22 model di Skenario A) -> bandingkan dengan Ridge terbaik
    best_per_model = df_sum.sort_values("cv_A_h1_mean", ascending=False).groupby("model", as_index=False).first()
    ridge_best_row = best_per_model[best_per_model["model"] == "Ridge"].iloc[0]
    oof_rbest_A = pd.read_parquet(ROOT_V2 / "results" / "pred" / f"{ridge_best_row['exp_id']}_oof_A.parquet")
    per_model_vs_ridge = []
    tidak_lebih_baik_dari_ridge = []
    for _, r in best_per_model.sort_values("cv_A_h1_mean", ascending=False).iterrows():
        oA = pd.read_parquet(ROOT_V2 / "results" / "pred" / f"{r['exp_id']}_oof_A.parquet")
        m_df = pd.merge(oA[["tanggal", "obs_h1", "pred_h1"]], oof_rbest_A[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_ref"))
        bt = _bootstrap_delta_dan_p(m_df, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42)
        unggul_nyata = (bt["CI95"][0] > 0.0)
        if r["model"] != "Ridge" and not unggul_nyata:
            tidak_lebih_baik_dari_ridge.append({
                "model": r["model"], "best_exp": r["exp_id"], "fitur": r["fitur"], "target": r["target"],
                "cv_A": r["cv_A_h1_str"], "dNSE_vs_Ridge_best": bt["dNSE"], "CI95": bt["CI95"],
            })
        per_model_vs_ridge.append({
            "model": r["model"], "best_exp": r["exp_id"], "fitur": r["fitur"], "target": r["target"],
            "cv_A": r["cv_A_h1_str"], "cv_B": r["cv_B_h1_str"], "seed_5_A": r["seed_5_A"],
            "dNSE_vs_Ridge_best": bt["dNSE"], "CI95": bt["CI95"], "unggul_nyata_dari_Ridge": unggul_nyata,
        })

    n_trials_total_csv = len(pd.read_csv(trials_path)) if trials_path.exists() else total_trials_run
    final_out = {
        "status": "BLOK 2 SELESAI (CV TERSELEKSI — BLOK 3 DITAHAN)",
        "total_eksperimen_blok2": len(exp_list),
        "total_trials_logged": n_trials_total_csv,
        "peringatan_hash_ganda": dup_hashes,
        "ridge_baseline_ref": ridge_base_id,
        "ridge_best_ref": ridge_best_row["exp_id"],
        "lstm_baseline_ref": lstm_base_id,
        "top_10_terbaik_skenario_A": top10_out,
        "ringkasan_22_model_vs_ridge_terbaik": per_model_vs_ridge,
        "model_tidak_lebih_baik_nyata_dari_ridge": tidak_lebih_baik_dari_ridge,
    }
    out_json = ROOT_V2 / "results" / "blok2_ringkasan.json"
    out_json.write_text(json.dumps(final_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== BLOK 2 SELESAI ({len(exp_list)} eksperimen | {n_trials_total_csv} trials | hash ganda={len(dup_hashes)}) ===", flush=True)


if __name__ == "__main__":
    main()
