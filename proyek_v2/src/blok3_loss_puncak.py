"""
Eksekutor Blok 3 — Fungsi Loss & Debit Puncak (4 Model x 6 Loss x Skenario A & B)
=================================================================================
Ketentuan:
1. Model: Ridge FS3 (log_rasio, pembanding resmi), CatBoost FS2 (log_Q), MLP FS1 (log_rasio, 5 seed),
   plus LightGBM FS2 (log_rasio) sebagai cadangan.
2. Varian loss: MSE, Huber (delta dari sigma residual latih), bobot puncak gamma=0.5 & 1.0,
   kuantil 0.1/0.5/0.9, dan NSE-loss (langsung di skala m3/s).
3. Semua prediksi dikembalikan ke m3/s sebelum evaluasi metrik:
   NSE_all, NSE_P90 (Q >= P90 latih), Galat_Puncak_%, POD, FAR, CSI, PBIAS (%).
4. Filter wajib: varian dengan |PBIAS| > 10% berstatus DITOLAK (|PBIAS|>10%).
5. Nested inner CV di dalam tiap fold; Skenario A (utama, 18:00 WIB t) & B (pembanding, 07:00 WIB t+1).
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
import torch.nn as nn
import yaml
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import HuberRegressor, QuantileRegressor, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

ROOT_V2 = Path(__file__).resolve().parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok2_kompetisi import (
    SEEDS_5,
    TCOLS,
    _decode_target,
    _encode_target,
    _split_inner_kronologis,
    bangun_fitur_fs,
)
from src.data_pipeline import ambil_uji_lama, buat_4fold_rolling_origin, hash_array, hash_dataframe
from src.langkah2_3_blok1_das import _bootstrap_delta_dan_p, _koreksi_ganda, muat_data_dengan_hujan_das
from src.metrics import evaluasi_horizon, hitung_nse
from src.models_blok2 import DEVICE, _MLPNet
from src.registry import _git_commit_short, tambah_atau_perbarui_baris_registry


def _hitung_metrik_puncak(y_obs: np.ndarray, y_pred: np.ndarray, p90_thr: float) -> Dict[str, float]:
    """Semua input wajib sudah dalam m3/s."""
    m = evaluasi_horizon(y_obs, y_pred, y_obs, p90_thr)
    mask_p90 = y_obs >= p90_thr
    nse_p90 = float(hitung_nse(y_obs[mask_p90], y_pred[mask_p90])) if np.sum(mask_p90) >= 5 else float("nan")
    # Galat puncak relatif rata-rata (%) pada hari Q >= P90
    galat_puncak_pct = float(100.0 * np.mean((y_pred[mask_p90] - y_obs[mask_p90]) / np.maximum(y_obs[mask_p90], 1e-6))) if np.sum(mask_p90) >= 1 else float("nan")
    return {
        "NSE_all": round(float(m["NSE"]), 4),
        "NSE_P90": round(nse_p90, 4),
        "Galat_Puncak_pct": round(galat_puncak_pct, 2),
        "PBIAS_pct": round(float(m["PBIAS"]), 2),
        "RMSE": round(float(m["RMSE"]), 2),
        "KGE": round(float(m["KGE"]), 4),
        "POD": round(float(m["POD_p90"]), 4),
        "FAR": round(float(m["FAR_p90"]), 4),
        "CSI": round(float(m["CSI_p90"]), 4),
        "ditolak_pbias": bool(abs(float(m["PBIAS"])) > 10.0),
    }


def _latih_mlp_loss(
    X_tr: np.ndarray,
    y_tr_t: np.ndarray,
    q_tr: np.ndarray,
    y_tr_m3: np.ndarray,
    X_va: np.ndarray,
    y_va_t: np.ndarray,
    q_va: np.ndarray,
    y_va_m3: np.ndarray,
    loss_name: str,
    target_name: str,
    hp: Dict[str, Any],
    seed: int,
    w_tr: np.ndarray | None = None,
    delta_huber: float = 0.25,
    quantile_q: float = 0.5,
) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    net = _MLPNet(X_tr.shape[1], int(hp["hidden"]), float(hp["dropout"]), out_dim=3).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=float(hp["lr"]), weight_decay=1e-4)

    Xtr_t = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    ytr_t = torch.tensor(y_tr_t, dtype=torch.float32, device=DEVICE)
    qtr_t = torch.tensor(np.maximum(q_tr.reshape(-1, 1), 1e-6), dtype=torch.float32, device=DEVICE)
    ytr_m = torch.tensor(y_tr_m3, dtype=torch.float32, device=DEVICE)
    wtr_t = torch.tensor(w_tr.reshape(-1, 1), dtype=torch.float32, device=DEVICE) if w_tr is not None else None

    Xva_t = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)
    yva_t = torch.tensor(y_va_t, dtype=torch.float32, device=DEVICE)
    qva_t = torch.tensor(np.maximum(q_va.reshape(-1, 1), 1e-6), dtype=torch.float32, device=DEVICE)
    yva_m = torch.tensor(y_va_m3, dtype=torch.float32, device=DEVICE)

    def _loss_fn(pred: torch.Tensor, yt: torch.Tensor, q_cur: torch.Tensor, ym: torch.Tensor, wt: torch.Tensor | None) -> torch.Tensor:
        if loss_name == "MSE":
            return torch.mean((pred - yt) ** 2)
        if loss_name == "Huber":
            return nn.functional.huber_loss(pred, yt, delta=delta_huber)
        if loss_name in ("bobot_g0.5", "bobot_g1.0"):
            sq = (pred - yt) ** 2
            return torch.mean(sq * wt) if wt is not None else torch.mean(sq)
        if loss_name == "quantile":
            err = yt - pred
            return torch.mean(torch.maximum(quantile_q * err, (quantile_q - 1.0) * err))
        if loss_name == "NSE-loss":
            # Dekode ke m3/s secara differentiable lalu minimalkan 1 - NSE
            if target_name == "log_rasio":
                pm = q_cur * torch.exp(torch.clamp(pred, -5.0, 5.0))
            elif target_name == "log_Q":
                pm = torch.expm1(torch.clamp(pred, -2.0, 10.0))
            else:
                pm = q_cur + pred
            num = torch.sum((pm - ym) ** 2, dim=0)
            den = torch.sum((ym - torch.mean(ym, dim=0, keepdim=True)) ** 2, dim=0) + 1e-6
            return torch.mean(num / den)
        raise ValueError(loss_name)

    best_val, best_state, no_imp = float("inf"), None, 0
    n_tr = Xtr_t.size(0)
    for _ in range(55):
        net.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        for i in range(0, n_tr, 128):
            idx = perm[i:i + 128]
            opt.zero_grad(set_to_none=True)
            wt_b = wtr_t[idx] if wtr_t is not None else None
            loss = _loss_fn(net(Xtr_t[idx]), ytr_t[idx], qtr_t[idx], ytr_m[idx], wt_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(_loss_fn(net(Xva_t), yva_t, qva_t, yva_m, None).item())
        if vl < best_val - 1e-6:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 10:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net


def _fit_pred_tabular_loss(
    model_name: str,
    loss_name: str,
    target_name: str,
    hp: Dict[str, Any],
    X_tr: np.ndarray,
    q_tr: np.ndarray,
    y_tr_m3: np.ndarray,
    X_ev: np.ndarray,
    q_ev: np.ndarray,
    quantile_q: float = 0.5,
) -> np.ndarray:
    """Melatih model tabular dengan varian loss yang diminta dan mengembalikan prediksi dalam m3/s."""
    need_scale = (model_name == "Ridge")
    if need_scale:
        sc = StandardScaler()
        Xtr_u = sc.fit_transform(X_tr)
        Xev_u = sc.transform(X_ev)
    else:
        Xtr_u, Xev_u = X_tr, X_ev

    # Untuk NSE-loss pada model non-differentiable: minimasi 1-NSE(m3/s) ekuivalen MSE langsung pada level m3/s
    eff_target = "level" if loss_name == "NSE-loss" else target_name
    y_tr_t = y_tr_m3 if eff_target == "level" else _encode_target(y_tr_m3, q_tr, eff_target)

    # Bobot puncak (diset dari Q_t+1 latih)
    w_tr = None
    if loss_name == "bobot_g0.5":
        w_tr = np.power(np.maximum(y_tr_m3[:, 0], 1e-3) / np.mean(y_tr_m3[:, 0]), 0.5)
    elif loss_name == "bobot_g1.0":
        w_tr = np.power(np.maximum(y_tr_m3[:, 0], 1e-3) / np.mean(y_tr_m3[:, 0]), 1.0)

    # Sigma target latih (untuk Huber delta = 1.35 * std)
    delta_h = float(max(1.35 * np.std(y_tr_t[:, 0]), 1e-3))

    preds_h = np.zeros((len(X_ev), 3), dtype=float)
    for j in range(3):
        yj = y_tr_t[:, j]
        if model_name == "Ridge":
            if loss_name in ("MSE", "NSE-loss"):
                m = Ridge(alpha=hp["alpha"], random_state=42).fit(Xtr_u, yj)
            elif loss_name in ("bobot_g0.5", "bobot_g1.0"):
                m = Ridge(alpha=hp["alpha"], random_state=42).fit(Xtr_u, yj, sample_weight=w_tr)
            elif loss_name == "Huber":
                m = HuberRegressor(alpha=hp["alpha"], epsilon=1.35, max_iter=500).fit(Xtr_u, yj)
            elif loss_name == "quantile":
                # Skala alpha QuantileRegressor lebih kecil daripada Ridge
                m = QuantileRegressor(quantile=quantile_q, alpha=hp["alpha"] / 2000.0, solver="highs").fit(Xtr_u, yj)
            else:
                raise ValueError(loss_name)
            preds_h[:, j] = m.predict(Xev_u)

        elif model_name == "CatBoost":
            cb_kw = dict(iterations=hp["iterations"], depth=hp["depth"], learning_rate=hp["learning_rate"],
                         random_seed=42, thread_count=-1, verbose=0, allow_writing_files=False)
            if loss_name in ("MSE", "NSE-loss", "bobot_g0.5", "bobot_g1.0"):
                m = CatBoostRegressor(loss_function="RMSE", **cb_kw).fit(Xtr_u, yj, sample_weight=w_tr)
            elif loss_name == "Huber":
                m = CatBoostRegressor(loss_function=f"Huber:delta={delta_h:.4f}", **cb_kw).fit(Xtr_u, yj)
            elif loss_name == "quantile":
                m = CatBoostRegressor(loss_function=f"Quantile:alpha={quantile_q:.2f}", **cb_kw).fit(Xtr_u, yj)
            else:
                raise ValueError(loss_name)
            preds_h[:, j] = m.predict(Xev_u)

        elif model_name == "LightGBM":
            lg_kw = dict(n_estimators=hp["n_estimators"], num_leaves=hp["num_leaves"], learning_rate=hp["learning_rate"],
                         min_child_samples=20, subsample=0.8, random_state=42, n_jobs=-1, verbose=-1)
            if loss_name in ("MSE", "NSE-loss", "bobot_g0.5", "bobot_g1.0"):
                m = LGBMRegressor(objective="regression", **lg_kw).fit(Xtr_u, yj, sample_weight=w_tr)
            elif loss_name == "Huber":
                m = LGBMRegressor(objective="huber", alpha=delta_h, **lg_kw).fit(Xtr_u, yj)
            elif loss_name == "quantile":
                m = LGBMRegressor(objective="quantile", alpha=quantile_q, **lg_kw).fit(Xtr_u, yj)
            else:
                raise ValueError(loss_name)
            preds_h[:, j] = m.predict(Xev_u)
        else:
            raise ValueError(model_name)

    if eff_target == "level":
        return np.maximum(preds_h, 0.0)
    return _decode_target(preds_h, q_ev, eff_target)


def jalankan_blok3() -> None:
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    git_c = _git_commit_short(ROOT_V2.parent)
    (ROOT_V2 / "results" / "pred").mkdir(parents=True, exist_ok=True)

    # 4 model Blok 3 sesuai ketentuan
    model_specs = [
        ("Ridge", "FS3", "log_rasio", [{"alpha": 10.0}, {"alpha": 50.0}, {"alpha": 200.0}]),
        ("CatBoost", "FS2", "log_Q", [{"iterations": 300, "depth": 4, "learning_rate": 0.04}, {"iterations": 350, "depth": 6, "learning_rate": 0.03}]),
        ("MLP", "FS1", "log_rasio", [{"hidden": 48, "lr": 1.0e-3, "dropout": 0.15}, {"hidden": 64, "lr": 1.0e-3, "dropout": 0.20}]),
        ("LightGBM", "FS2", "log_rasio", [{"n_estimators": 200, "num_leaves": 15, "learning_rate": 0.04}, {"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.03}]),
    ]
    losses = ["MSE", "Huber", "bobot_g0.5", "bobot_g1.0", "quantile_0.1_0.5_0.9", "NSE-loss"]

    # Cache data
    cache_fs: Dict[Tuple[str, str], Tuple[pd.DataFrame, List[str]]] = {}
    h_data_A = ""
    for sk in ("A", "B"):
        df_h = muat_data_dengan_hujan_das(cfg, sk, include_pda_2014=False)
        if sk == "A":
            h_data_A = hash_dataframe(df_h)
        for fs in ("FS1", "FS2", "FS3"):
            cache_fs[(sk, fs)] = bangun_fitur_fs(df_h, fs, jendela=7)

    hasil_all: Dict[str, List[Dict[str, Any]]] = {"Skenario_A": [], "Skenario_B": []}
    oof_store: Dict[Tuple[str, str, str], pd.DataFrame] = {}
    comp_records: List[Dict[str, Any]] = []

    exp_num = 175
    print("=== BLOK 3: FUNGSI LOSS & DEBIT PUNCAK (4 MODEL x 6 LOSS x SKENARIO A & B) ===", flush=True)

    for mdl_name, fs_name, tgt_name, hp_grid in model_specs:
        for loss_name in losses:
            eid = f"EXP_part{exp_num}"
            exp_num += 1
            t0 = time.time()
            per_sk: Dict[str, Dict[str, Any]] = {}

            for sk in ("A", "B"):
                df_f, feats = cache_fs[(sk, fs_name)]
                folds = buat_4fold_rolling_origin(df_f, cfg)
                oof_rows = []
                cov80_list, width80_list = [], []
                p90_folds = []

                for fid, ftr, fva in folds:
                    X_tr = ftr[feats].to_numpy(dtype=np.float32)
                    q_tr = ftr["debit_t"].to_numpy()
                    y_tr = ftr[TCOLS].to_numpy()
                    X_va = fva[feats].to_numpy(dtype=np.float32)
                    q_va = fva["debit_t"].to_numpy()
                    y_va = fva[TCOLS].to_numpy()
                    p90_f = float(np.percentile(q_tr, 90))
                    p90_folds.append(p90_f)

                    # Nested inner selection
                    idx1, idx2 = _split_inner_kronologis(len(ftr), gap=3, frac_train=0.82)
                    best_hp, best_in = hp_grid[0], -1e9
                    base_loss_key = "quantile" if loss_name.startswith("quantile") else loss_name

                    if mdl_name != "MLP":
                        for hp in hp_grid:
                            p_in = _fit_pred_tabular_loss(mdl_name, base_loss_key, tgt_name, hp, X_tr[idx1], q_tr[idx1], y_tr[idx1], X_tr[idx2], q_tr[idx2], quantile_q=0.5)
                            sc_in = hitung_nse(y_tr[idx2, 0], p_in[:, 0])
                            if sc_in > best_in:
                                best_in, best_hp = sc_in, hp
                        if loss_name.startswith("quantile"):
                            p10 = _fit_pred_tabular_loss(mdl_name, "quantile", tgt_name, best_hp, X_tr, q_tr, y_tr, X_va, q_va, quantile_q=0.10)
                            p50 = _fit_pred_tabular_loss(mdl_name, "quantile", tgt_name, best_hp, X_tr, q_tr, y_tr, X_va, q_va, quantile_q=0.50)
                            p90_p = _fit_pred_tabular_loss(mdl_name, "quantile", tgt_name, best_hp, X_tr, q_tr, y_tr, X_va, q_va, quantile_q=0.90)
                            pv = p50
                            cov80_list.append(float(np.mean((y_va[:, 0] >= p10[:, 0]) & (y_va[:, 0] <= p90_p[:, 0]))))
                            width80_list.append(float(np.mean(p90_p[:, 0] - p10[:, 0])))
                        else:
                            pv = _fit_pred_tabular_loss(mdl_name, base_loss_key, tgt_name, best_hp, X_tr, q_tr, y_tr, X_va, q_va)
                    else:
                        sc_in_s = StandardScaler()
                        X1_s = sc_in_s.fit_transform(X_tr[idx1])
                        X2_s = sc_in_s.transform(X_tr[idx2])
                        Xva_s = sc_in_s.transform(X_va)
                        y1_t = _encode_target(y_tr[idx1], q_tr[idx1], tgt_name)
                        y2_t = _encode_target(y_tr[idx2], q_tr[idx2], tgt_name)
                        delta_h = float(max(1.35 * np.std(y1_t[:, 0]), 1e-3))
                        w1 = None
                        if loss_name == "bobot_g0.5":
                            w1 = np.power(np.maximum(y_tr[idx1, 0], 1e-3) / np.mean(y_tr[idx1, 0]), 0.5)
                        elif loss_name == "bobot_g1.0":
                            w1 = np.power(np.maximum(y_tr[idx1, 0], 1e-3) / np.mean(y_tr[idx1, 0]), 1.0)

                        for hp in hp_grid:
                            net_i = _latih_mlp_loss(X1_s, y1_t, q_tr[idx1], y_tr[idx1], X2_s, y2_t, q_tr[idx2], y_tr[idx2],
                                                    base_loss_key, tgt_name, hp, seed=42, w_tr=w1, delta_huber=delta_h, quantile_q=0.5)
                            with torch.no_grad():
                                p_in = _decode_target(net_i(torch.tensor(X2_s, dtype=torch.float32, device=DEVICE)).cpu().numpy(), q_tr[idx2], tgt_name)
                            sc_in = hitung_nse(y_tr[idx2, 0], p_in[:, 0])
                            if sc_in > best_in:
                                best_in, best_hp = sc_in, hp

                        if loss_name.startswith("quantile"):
                            q_preds = {}
                            for qv in (0.10, 0.50, 0.90):
                                ps5 = []
                                for s in SEEDS_5:
                                    net_s = _latih_mlp_loss(X1_s, y1_t, q_tr[idx1], y_tr[idx1], X2_s, y2_t, q_tr[idx2], y_tr[idx2],
                                                            "quantile", tgt_name, best_hp, seed=s, delta_huber=delta_h, quantile_q=qv)
                                    with torch.no_grad():
                                        ps5.append(_decode_target(net_s(torch.tensor(Xva_s, dtype=torch.float32, device=DEVICE)).cpu().numpy(), q_va, tgt_name))
                                q_preds[qv] = np.mean(ps5, axis=0)
                            p10, pv, p90_p = q_preds[0.10], q_preds[0.50], q_preds[0.90]
                            cov80_list.append(float(np.mean((y_va[:, 0] >= p10[:, 0]) & (y_va[:, 0] <= p90_p[:, 0]))))
                            width80_list.append(float(np.mean(p90_p[:, 0] - p10[:, 0])))
                        else:
                            ps5 = []
                            for s in SEEDS_5:
                                net_s = _latih_mlp_loss(X1_s, y1_t, q_tr[idx1], y_tr[idx1], X2_s, y2_t, q_tr[idx2], y_tr[idx2],
                                                        base_loss_key, tgt_name, best_hp, seed=s, w_tr=w1, delta_huber=delta_h)
                                with torch.no_grad():
                                    ps5.append(_decode_target(net_s(torch.tensor(Xva_s, dtype=torch.float32, device=DEVICE)).cpu().numpy(), q_va, tgt_name))
                            pv = np.mean(ps5, axis=0)

                    row_df = pd.DataFrame({
                        "tanggal": fva["tanggal"].values,
                        "obs_h1": y_va[:, 0], "pred_h1": pv[:, 0],
                        "obs_h2": y_va[:, 1], "pred_h2": pv[:, 1],
                        "obs_h3": y_va[:, 2], "pred_h3": pv[:, 2],
                        "p90_thr": p90_f,
                    })
                    if loss_name.startswith("quantile"):
                        row_df["pred_q10_h1"] = p10[:, 0]
                        row_df["pred_q90_h1"] = p90_p[:, 0]
                    oof_rows.append(row_df)

                df_oof = pd.concat(oof_rows, ignore_index=True)
                oof_store[(sk, mdl_name, loss_name)] = df_oof
                df_oof.to_parquet(ROOT_V2 / "results" / "pred" / f"B3_{mdl_name}_{loss_name}_oof_{sk}.parquet", index=False)

                # Hitung metrik OOF dalam m3/s (p90 = rata-rata P90 latih 4 fold; evaluasi per-baris juga konsisten)
                p90_ref = float(np.mean(p90_folds))
                mt = _hitung_metrik_puncak(df_oof["obs_h1"].to_numpy(), df_oof["pred_h1"].to_numpy(), p90_ref)
                if cov80_list:
                    mt["cakupan_80pct"] = round(100.0 * float(np.mean(cov80_list)), 1)
                    mt["lebar_80_m3s"] = round(float(np.mean(width80_list)), 1)

                delta_vs_mse = None
                if loss_name != "MSE":
                    base_oof = oof_store[(sk, mdl_name, "MSE")]
                    mdf = pd.merge(df_oof[["tanggal", "obs_h1", "pred_h1"]], base_oof[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_mse"))
                    delta_vs_mse = _bootstrap_delta_dan_p(mdf, "obs_h1", "pred_h1", "pred_h1_mse", 14, 1000, 42)
                    comp_records.append({"skenario": sk, "model": mdl_name, "loss": loss_name, "ref": delta_vs_mse})

                rec = {
                    "exp_id": eid, "model": mdl_name, "fitur": fs_name, "target": tgt_name, "loss": loss_name,
                    "metrik_h1_m3s": mt, "delta_vs_MSE": delta_vs_mse,
                }
                hasil_all[f"Skenario_{sk}"].append(rec)
                per_sk[sk] = rec

            rA, rB = per_sk["A"]["metrik_h1_m3s"], per_sk["B"]["metrik_h1_m3s"]
            status_reg = "DITOLAK_PBIAS" if rA["ditolak_pbias"] else "SELESAI"
            tambah_atau_perbarui_baris_registry(ROOT_V2, {
                "exp_id": eid, "blok": "Blok 3", "status": status_reg,
                "model": f"{mdl_name}_{fs_name}", "fitur": fs_name, "target": tgt_name, "loss": loss_name, "window": "7",
                "waktu_terbit_prediksi": "18:00 WIB hari t (Skenario A utama); pembanding 07:00 WIB t+1 (Skenario B)",
                "hyperparameter_terbaik": json.dumps({"A": per_sk["A"]["metrik_h1_m3s"], "B": per_sk["B"]["metrik_h1_m3s"]}, ensure_ascii=False),
                "cv_NSE_h1_mean_std": f"{rA['NSE_all']:.4f} (OOF)",
                "durasi_detik": round(time.time() - t0, 2),
                "hash_data": h_data_A,
                "hash_prediksi": hash_array(oof_store[("A", mdl_name, loss_name)][["pred_h1", "pred_h2", "pred_h3"]].to_numpy()),
                "git_commit": git_c,
                "catatan": f"Blok 3 {mdl_name} {loss_name} | A: NSE={rA['NSE_all']:.4f} NSE_P90={rA['NSE_P90']:.4f} PBIAS={rA['PBIAS_pct']:+.2f}% CSI={rA['CSI']:.3f} | B: NSE={rB['NSE_all']:.4f} PBIAS={rB['PBIAS_pct']:+.2f}%",
            })
            flag = " [DITOLAK |PBIAS|>10%]" if rA["ditolak_pbias"] else ""
            print(
                f"[{eid}] {mdl_name:<8} {loss_name:<20} | A: NSE={rA['NSE_all']:.4f} P90={rA['NSE_P90']:.4f} PBIAS={rA['PBIAS_pct']:+.2f}% CSI={rA['CSI']:.3f} | "
                f"B: NSE={rB['NSE_all']:.4f} PBIAS={rB['PBIAS_pct']:+.2f}%{flag} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    # Koreksi perbandingan ganda (m = 4 model x 5 loss non-MSE = 20 per skenario; 40 gabungan)
    mt_summary = {}
    for sk in ("A", "B"):
        recs = [r for r in comp_records if r["skenario"] == sk]
        ph, qf = _koreksi_ganda([r["ref"]["p_raw"] for r in recs])
        for r, p_h, q_f in zip(recs, ph, qf):
            r["ref"]["p_holm"] = p_h
            r["ref"]["q_fdr"] = q_f
        mt_summary[f"Skenario_{sk}"] = {
            "m_perbandingan": len(recs),
            "nyata_raw_p005": sum(1 for r in recs if r["ref"]["nyata_raw"]),
            "nyata_holm_p005": sum(1 for x in ph if x < 0.05),
            "nyata_fdr_q005": sum(1 for x in qf if x < 0.05),
        }
    mt_summary["total_perbandingan_A_dan_B"] = len(comp_records)

    out_path = ROOT_V2 / "results" / "blok3_ringkasan.json"
    out_path.write_text(json.dumps({
        "status": "BLOK 3 SELESAI",
        "koreksi_perbandingan_ganda": mt_summary,
        "hasil": hasil_all,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== BLOK 3 SELESAI -> {out_path} ===", flush=True)


if __name__ == "__main__":
    jalankan_blok3()
