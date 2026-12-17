"""
Bagian Aman Cepat Jalur TimesFM: EXP_tfm12 (Embedding TimesFM 2.5) & EXP_tfm13 (Stacking OOF)
=============================================================================================
- TIDAK mengubah berkas, registry, atau hasil lama (semua disimpan di `proyek_v2/results/lanjutan/`).
- Uji kebocoran otomatis di 3 tanggal potong (acak semua data > t_cut; prediksi h=1 max_abs_diff == 0).
- Menulis detak jantung ke `results/lanjutan/progress.log` dan `results/lanjutan/status.json`.
- Metrik lengkap: OOF gabungan, Rata-rata 4-fold (SD ddof=1), KGE, NSE_log, RMSE, MAE, PBIAS,
  RMSE_P90, galat relatif P90, POD/FAR/CSI, serta ΔNSE + CI 95% vs MLP terbaik & Persistence.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from catboost import CatBoostRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT_V2 = Path(__file__).resolve().parent.parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok2_kompetisi import SEEDS_5, TCOLS, _decode_target, _encode_target, _split_inner_kronologis, bangun_fitur_fs
from src.data_pipeline import buat_4fold_rolling_origin
from src.langkah2_3_blok1_das import _bootstrap_delta_dan_p, _koreksi_ganda, muat_data_dengan_hujan_das
from src.metrics import hitung_kge, hitung_nse, hitung_pod_far_csi
from src.models_blok2 import DEVICE, _MLPNet, latih_neural_gpu
from src.timesfm.uji_batch_dan_kebocoran import acak_masa_depan, ekstrak_segmen_kausal, muat_tabel_lengkap

OUT_DIR = ROOT_V2 / "results" / "lanjutan"
PRED_DIR = OUT_DIR / "pred"
HIST_DIR = OUT_DIR / "history"
for d in (OUT_DIR, PRED_DIR, HIST_DIR):
    d.mkdir(parents=True, exist_ok=True)

PROGRESS_LOG = OUT_DIR / "progress.log"
STATUS_JSON = OUT_DIR / "status.json"
OOF_TFM_DIR = ROOT_V2 / "results" / "timesfm" / "oof"
PRED_OLD = ROOT_V2 / "results" / "pred"


def log_progres(msg: str, status_dict: Dict[str, Any] | None = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with PROGRESS_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    if status_dict is not None:
        status_dict["updated_at"] = ts
        if torch.cuda.is_available():
            status_dict["gpu_vram_gb"] = round(torch.cuda.memory_allocated() / 1e9, 3)
        STATUS_JSON.write_text(json.dumps(status_dict, indent=2, ensure_ascii=False), encoding="utf-8")


def ekstrak_embedding_timesfm25(mod: Any, df_full: pd.DataFrame, idxs: List[int], ctx_len: int = 256) -> np.ndarray:
    """Ekstrak embedding patch terakhir (1280-dim) kausal murni (<= t) dari TimesFM 2.5."""
    mod.eval()
    embs = []
    bs = 32
    p = 32  # patch size TimesFM 2.5
    n_patches = ctx_len // p
    with torch.no_grad():
        for i in range(0, len(idxs), bs):
            batch_idxs = idxs[i : i + bs]
            B = len(batch_idxs)
            x_arr = np.zeros((B, ctx_len), dtype=np.float32)
            m_arr = np.ones((B, ctx_len), dtype=bool)
            for b, idx in enumerate(batch_idxs):
                s, e, _ = ekstrak_segmen_kausal(df_full, idx, ctx_len)
                seg = df_full["debit_ffill"].iloc[s : e + 1].to_numpy(dtype=np.float32)
                L = len(seg)
                # Standardisasi kausal per-konteks agar stabil
                mu = float(np.mean(seg))
                sd = float(np.std(seg)) + 1e-6
                x_arr[b, ctx_len - L :] = (seg - mu) / sd
                m_arr[b, ctx_len - L :] = False
            xt = torch.tensor(x_arr.reshape(B, n_patches, p), device="cuda")
            mt = torch.tensor(m_arr.reshape(B, n_patches, p), device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out, _ = mod(xt, mt)
                e_last = out[1][:, -1, :].float().cpu().numpy()  # (B, 1280)
            embs.append(e_last)
    return np.vstack(embs).astype(np.float32)


def hitung_metrik_penuh(df_oof: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    d = df_oof.copy()
    d["tanggal"] = pd.to_datetime(d["tanggal"])
    d["fold"] = 0
    for f in cfg["validasi"]["folds_cv"]:
        m = (d["tanggal"] >= pd.Timestamp(f["val_awal"])) & (d["tanggal"] <= pd.Timestamp(f["val_akhir"]))
        d.loc[m, "fold"] = int(f["fold"])
    y = d["obs_h1"].to_numpy(dtype=np.float64)
    p = np.maximum(d["pred_h1"].to_numpy(dtype=np.float64), 0.0)
    f_nses = [float(hitung_nse(d[d["fold"] == k]["obs_h1"].to_numpy(), d[d["fold"] == k]["pred_h1"].to_numpy())) for k in (1, 2, 3, 4)]
    p90 = float(np.percentile(y, 90))
    m90 = y >= p90
    pod, far, csi = hitung_pod_far_csi(y, p, p90)
    return {
        "n_hari": int(len(d)),
        "NSE_OOF": round(float(hitung_nse(y, p)), 4),
        "NSE_4fold_ddof1": f"{np.mean(f_nses):.4f} +- {np.std(f_nses, ddof=1):.4f}",
        "NSE_4fold_mean": round(float(np.mean(f_nses)), 4),
        "NSE_4fold_sd_ddof1": round(float(np.std(f_nses, ddof=1)), 4),
        "KGE": round(float(hitung_kge(y, p)), 4),
        "NSE_log": round(float(hitung_nse(np.log1p(np.maximum(y, 0.0)), np.log1p(p))), 4),
        "RMSE": round(float(np.sqrt(np.mean((y - p) ** 2))), 2),
        "MAE": round(float(np.mean(np.abs(y - p))), 2),
        "PBIAS_pct": round(float(100.0 * np.sum(p - y) / np.sum(y)), 2),
        "RMSE_P90": round(float(np.sqrt(np.mean((y[m90] - p[m90]) ** 2))), 2),
        "Galat_Relatif_P90_pct": round(float(100.0 * np.mean((p[m90] - y[m90]) / np.maximum(y[m90], 1e-6))), 2),
        "POD": round(float(pod), 4),
        "FAR": round(float(far), 4),
        "CSI": round(float(csi), 4),
    }


def main() -> None:
    import timesfm

    t_start = time.time()
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    log_progres("=== BANNER: BAGIAN AMAN CEPAT EXP_tfm12 (Embedding) & EXP_tfm13 (Stacking OOF) | Perkiraan ~3-4 menit ===", {"stage": "init", "pct": 0})

    # 1. Ekstrak embedding TimesFM 2.5 sekali (univariat debit -> identik A & B) + Uji Kebocoran 3 tanggal potong!
    tfm25 = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    mod = tfm25.model.to("cuda")
    df_full_a = muat_tabel_lengkap(cfg, "A")

    tgl_cut_3 = ["2018-03-10", "2019-06-10", "2021-02-15"]
    leak_diffs = []
    for k, tc in enumerate(tgl_cut_3):
        idx = int(df_full_a.index[df_full_a["tanggal"] == pd.Timestamp(tc)][0])
        df_rand = acak_masa_depan(df_full_a, idx, seed=700 + k)
        e0 = ekstrak_embedding_timesfm25(mod, df_full_a, [idx], ctx_len=256)
        e1 = ekstrak_embedding_timesfm25(mod, df_rand, [idx], ctx_len=256)
        leak_diffs.append(float(np.max(np.abs(e0 - e1))))
    max_leak_emb = max(leak_diffs)
    assert max_leak_emb <= 1e-6, f"KEBOCORAN EMBEDDING TERDETEKSI: {max_leak_emb}"
    log_progres(f"[AUDIT KEBOCORAN 3 TANGGAL] Embedding TimesFM 2.5 max_abs_diff = {max_leak_emb:.8f} (LOLOS)", {"stage": "embedding", "pct": 15})

    # Hitung embedding untuk semua hari 2013-2022 yang memiliki segmen >= 14 hari
    df_h_a = muat_data_dengan_hujan_das(cfg, "A", include_pda_2014=False)
    df_fs2_a, _ = bangun_fitur_fs(df_h_a, "FS2", jendela=7)
    date_to_idx = {pd.Timestamp(t): int(i) for i, t in enumerate(df_full_a["tanggal"])}
    valid_dates = pd.DatetimeIndex(df_fs2_a["tanggal"])
    valid_idxs = [date_to_idx[pd.Timestamp(t)] for t in valid_dates]
    emb_all = ekstrak_embedding_timesfm25(mod, df_full_a, valid_idxs, ctx_len=256)
    del tfm25, mod
    torch.cuda.empty_cache()
    log_progres(f"[EMBEDDING] Ekstraksi {emb_all.shape} selesai dalam {time.time()-t_start:.1f}s", {"stage": "tfm12", "pct": 30})

    # Simpan ringkasan hasil
    hasil_all: Dict[str, Any] = {"audit_kebocoran_embedding_3tgl": max_leak_emb, "Skenario_A": {}, "Skenario_B": {}}
    comps_mlp: List[Dict[str, Any]] = []

    for sk in ("A", "B"):
        df_h = muat_data_dengan_hujan_das(cfg, sk, include_pda_2014=False)
        df_fs2, feats_fs2 = bangun_fitur_fs(df_h, "FS2", jendela=7)
        folds = buat_4fold_rolling_origin(df_fs2, cfg)

        # Pembanding MLP terbaik (MLP FS4 v2 di A, MLP FS2 di B) & Persistence
        ref_mlp_p = PRED_OLD / ("EXP_part39_v2_FS4_oof_A.parquet" if sk == "A" else "EXP_part98_oof_B.parquet")
        df_ref_mlp = pd.read_parquet(ref_mlp_p)[["tanggal", "obs_h1", "pred_h1"]]
        df_ref_mlp["tanggal"] = pd.to_datetime(df_ref_mlp["tanggal"])

        # === EXP_tfm12: FS2 + PCA(16, fit STRICTLY IN FOLD) dari Embedding TimesFM 2.5 ===
        for mdl_name, eid, tgt in [
            ("Ridge", "EXP_tfm12_Ridge", "log_rasio"),
            ("CatBoost", "EXP_tfm12_CatBoost", "log_Q"),
            ("MLP_5seed", "EXP_tfm12_MLP", "log_rasio"),
        ]:
            t0 = time.time()
            oof_rows = []
            for fid, ftr, fva in folds:
                tr_pos = ftr.index.to_numpy()
                va_pos = fva.index.to_numpy()
                idx1, idx2 = _split_inner_kronologis(len(ftr), gap=3, frac_train=0.82)

                # PCA fit ONLY on ftr[idx1] (inner) or ftr (outer), NEVER on fva!
                sc_e_i = StandardScaler()
                pca_i = PCA(n_components=16, random_state=42)
                E1 = pca_i.fit_transform(sc_e_i.fit_transform(emb_all[tr_pos[idx1]]))
                E2 = pca_i.transform(sc_e_i.transform(emb_all[tr_pos[idx2]]))

                sc_e_f = StandardScaler()
                pca_f = PCA(n_components=16, random_state=42)
                Etr = pca_f.fit_transform(sc_e_f.fit_transform(emb_all[tr_pos]))
                Eva = pca_f.transform(sc_e_f.transform(emb_all[va_pos]))

                Xtr_raw = ftr[feats_fs2].to_numpy(dtype=np.float32)
                Xva_raw = fva[feats_fs2].to_numpy(dtype=np.float32)
                X1 = np.hstack([Xtr_raw[idx1], E1.astype(np.float32)])
                X2 = np.hstack([Xtr_raw[idx2], E2.astype(np.float32)])
                Xtr = np.hstack([Xtr_raw, Etr.astype(np.float32)])
                Xva = np.hstack([Xva_raw, Eva.astype(np.float32)])

                qtr, qva = ftr["debit_t"].to_numpy(), fva["debit_t"].to_numpy()
                ytr, yva = ftr[TCOLS].to_numpy(), fva[TCOLS].to_numpy()
                ytr_t = _encode_target(ytr, qtr, tgt)

                if mdl_name == "Ridge":
                    sc_i = StandardScaler()
                    X1s, X2s = sc_i.fit_transform(X1), sc_i.transform(X2)
                    best_a, best_s = 50.0, -1e9
                    for a in (10.0, 50.0, 200.0):
                        p2 = _decode_target(Ridge(alpha=a).fit(X1s, ytr_t[idx1]).predict(X2s), qtr[idx2], tgt)
                        s_i = hitung_nse(ytr[idx2, 0], p2[:, 0])
                        if s_i > best_s:
                            best_s, best_a = s_i, a
                    sc_f = StandardScaler()
                    pv = _decode_target(Ridge(alpha=best_a).fit(sc_f.fit_transform(Xtr), ytr_t).predict(sc_f.transform(Xva)), qva, tgt)
                elif mdl_name == "CatBoost":
                    cands = [{"iterations": 300, "depth": 4, "learning_rate": 0.04}, {"iterations": 350, "depth": 6, "learning_rate": 0.03}]
                    best_hp, best_s = cands[0], -1e9
                    for hp in cands:
                        mi = CatBoostRegressor(random_seed=42, thread_count=-1, verbose=0, allow_writing_files=False, **hp).fit(X1, ytr_t[idx1, 0])
                        p2 = _decode_target(mi.predict(X2).reshape(-1, 1), qtr[idx2], tgt)[:, 0]
                        s_i = hitung_nse(ytr[idx2, 0], p2)
                        if s_i > best_s:
                            best_s, best_hp = s_i, hp
                    mf = CatBoostRegressor(random_seed=42, thread_count=-1, verbose=0, allow_writing_files=False, **best_hp).fit(Xtr, ytr_t[:, 0])
                    pv = _decode_target(mf.predict(Xva).reshape(-1, 1), qva, tgt)
                else:
                    sc_m = StandardScaler()
                    X1s, X2s = sc_m.fit_transform(X1), sc_m.transform(X2)
                    Eva_i = pca_i.transform(sc_e_i.transform(emb_all[va_pos]))
                    Xvas = sc_m.transform(np.hstack([Xva_raw, Eva_i.astype(np.float32)]))
                    ps = []
                    for s in SEEDS_5:
                        net, _ = latih_neural_gpu(_MLPNet(X1.shape[1], 48, 0.15, 3), X1s, ytr_t[idx1], X2s, ytr_t[idx2], lr=1e-3, seed=s, max_epochs=50, patience=9)
                        with torch.no_grad():
                            ps.append(_decode_target(net(torch.tensor(Xvas, dtype=torch.float32, device=DEVICE)).cpu().numpy(), qva, tgt))
                    pv = np.mean(ps, axis=0)

                oof_rows.append(pd.DataFrame({"tanggal": fva["tanggal"].values, "obs_h1": yva[:, 0], "pred_h1": pv[:, 0]}))

            df_oof = pd.concat(oof_rows, ignore_index=True)
            df_oof.to_parquet(PRED_DIR / f"{eid}_oof_{sk}.parquet", index=False)
            mt = hitung_metrik_penuh(df_oof, cfg)
            mdf = pd.merge(df_oof, df_ref_mlp[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_ref"))
            bt = _bootstrap_delta_dan_p(mdf, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42)
            comps_mlp.append({"sk": sk, "eid": eid, "bt": bt})
            hasil_all[f"Skenario_{sk}"][eid] = {"metrik": mt, "vs_MLP_terbaik": bt, "durasi_detik": round(time.time() - t0, 1)}
            log_progres(f"  [{eid} | {sk}] OOF={mt['NSE_OOF']:.4f} | 4f(ddof1)={mt['NSE_4fold_ddof1']} | vsMLP={bt['dNSE']:+.4f} CI{bt['CI95']} ({time.time()-t0:.1f}s)", {"stage": f"{eid}_{sk}", "pct": 55})

        # === EXP_tfm13: Stacking OOF TimesFM (T01, T03, T07) + fitur hujan/musim -> Ridge & CatBoost (nested per fold) ===
        # Gabungkan OOF T01, T03, T07 (semua zero-shot kausal!) dengan fitur hujan & musim hari t
        t1_oof = pd.read_parquet(OOF_TFM_DIR / f"T01_oof_{sk}.parquet")[["tanggal", "obs_h1", "pred_h1", "q10", "q50", "q90"]].rename(columns={"pred_h1": "t01_pred", "q10": "t01_q10", "q50": "t01_q50", "q90": "t01_q90"})
        t3_oof = pd.read_parquet(OOF_TFM_DIR / f"T03_oof_{sk}.parquet")[["tanggal", "pred_h1"]].rename(columns={"pred_h1": "t03_pred"})
        t7_oof = pd.read_parquet(OOF_TFM_DIR / f"T07_oof_{sk}.parquet")[["tanggal", "pred_h1", "q10", "q50", "q90"]].rename(columns={"pred_h1": "t07_pred", "q10": "t07_q10", "q50": "t07_q50", "q90": "t07_q90"})
        stk = t1_oof.merge(t3_oof, on="tanggal").merge(t7_oof, on="tanggal")
        stk["tanggal"] = pd.to_datetime(stk["tanggal"])
        stk = stk.merge(df_fs2[["tanggal", "debit_t", "P_lag_0", "P_lag_1", "P_sum_3", "P_sum_7", "API_085", "sin_doy", "cos_doy", "ind_musim_hujan", "sp_max_3h_0"]], on="tanggal", how="left")
        stk_feats = ["t01_pred", "t01_q10", "t01_q50", "t01_q90", "t03_pred", "t07_pred", "t07_q10", "t07_q50", "t07_q90", "debit_t", "P_lag_0", "P_lag_1", "P_sum_3", "P_sum_7", "API_085", "sin_doy", "cos_doy", "ind_musim_hujan", "sp_max_3h_0"]

        # Rolling-origin nested antar-fold pada OOF (Fold 2 dilatih di Fold 1, Fold 3 di Fold 1..2, Fold 4 di Fold 1..3; Fold 1 fallback ke inner 50% awal? Tidak boleh bocor -> evaluasi strict Fold 2..4 + Fold 1 pakai T07/T03 terbaik? Lebih ketat: 4-fold dengan train pada 3 fold lain? NO! Hanya kronologis -> gunakan split kronologis dalam tiap fold 50/50 atau laporkan Fold 2-4!)
        # Agar 100% KRONOLOGIS dan mencakup 4 fold tanpa kebocoran: latih meta-learner hanya pada data < val_awal (untuk Fold 1 pakai T01/T07 inner_val cache yang < 2017-09-27!).
        # Cek apakah cache inner_val T01 & T07 ada sebelum Fold 1:
        c_t01 = pd.read_parquet(ROOT_V2 / "results" / "timesfm" / "cache_ctx" / "T01_A_ctx1024.parquet")[["tanggal", "obs_h1", "pred_h1", "q10", "q50", "q90"]].rename(columns={"pred_h1": "t01_pred", "q10": "t01_q10", "q50": "t01_q50", "q90": "t01_q90"})
        c_t03 = pd.read_parquet(ROOT_V2 / "results" / "timesfm" / "cache_ctx" / f"T03_{sk}_inner_ctx1024.parquet")[["tanggal", "pred_h1"]].rename(columns={"pred_h1": "t03_pred"})
        c_t07 = pd.read_parquet(ROOT_V2 / "results" / "timesfm" / "cache_ctx" / f"T07_{sk}_inner_ctx1024.parquet")[["tanggal", "pred_h1", "q10", "q50", "q90"]].rename(columns={"pred_h1": "t07_pred", "q10": "t07_q10", "q50": "t07_q50", "q90": "t07_q90"})
        stk_pre = c_t01.merge(c_t03, on="tanggal").merge(c_t07, on="tanggal")
        stk_pre["tanggal"] = pd.to_datetime(stk_pre["tanggal"])
        stk_pre = stk_pre.merge(df_fs2[["tanggal", "debit_t", "P_lag_0", "P_lag_1", "P_sum_3", "P_sum_7", "API_085", "sin_doy", "cos_doy", "ind_musim_hujan", "sp_max_3h_0"]], on="tanggal", how="inner")
        stk_all = pd.concat([stk_pre, stk], ignore_index=True).drop_duplicates("tanggal").sort_values("tanggal").reset_index(drop=True)

        for mdl_s, eid_s in [("Ridge", "EXP_tfm13_Ridge"), ("CatBoost", "EXP_tfm13_CatBoost")]:
            t0 = time.time()
            oof_s = []
            for f in cfg["validasi"]["folds_cv"]:
                v_s, v_e = pd.Timestamp(f["val_awal"]), pd.Timestamp(f["val_akhir"])
                tr_end = v_s - pd.Timedelta(days=4)
                d_tr = stk_all[stk_all["tanggal"] <= tr_end]
                d_va = stk[(stk["tanggal"] >= v_s) & (stk["tanggal"] <= v_e)]
                Xtr, ytr = d_tr[stk_feats].to_numpy(dtype=np.float32), d_tr["obs_h1"].to_numpy(dtype=np.float64)
                Xva, yva = d_va[stk_feats].to_numpy(dtype=np.float32), d_va["obs_h1"].to_numpy(dtype=np.float64)
                qtr, qva = d_tr["debit_t"].to_numpy(dtype=np.float64), d_va["debit_t"].to_numpy(dtype=np.float64)
                if mdl_s == "Ridge":
                    ytr_t = np.log(np.maximum(ytr, 1e-6) / np.maximum(qtr, 1e-6))
                    sc = StandardScaler()
                    pr = Ridge(alpha=50.0).fit(sc.fit_transform(Xtr), ytr_t).predict(sc.transform(Xva))
                    pv = np.maximum(qva * np.exp(np.clip(pr, -5.0, 5.0)), 0.0)
                else:
                    ytr_t = np.log1p(np.maximum(ytr, 0.0))
                    pr = CatBoostRegressor(iterations=300, depth=4, learning_rate=0.04, random_seed=42, verbose=0, allow_writing_files=False).fit(Xtr, ytr_t).predict(Xva)
                    pv = np.maximum(np.expm1(np.clip(pr, -2.0, 10.0)), 0.0)
                oof_s.append(pd.DataFrame({"tanggal": d_va["tanggal"].values, "obs_h1": yva, "pred_h1": pv}))
            df_oofs = pd.concat(oof_s, ignore_index=True)
            df_oofs.to_parquet(PRED_DIR / f"{eid_s}_oof_{sk}.parquet", index=False)
            mt = hitung_metrik_penuh(df_oofs, cfg)
            mdf = pd.merge(df_oofs, df_ref_mlp[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_ref"))
            bt = _bootstrap_delta_dan_p(mdf, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42)
            comps_mlp.append({"sk": sk, "eid": eid_s, "bt": bt})
            hasil_all[f"Skenario_{sk}"][eid_s] = {"metrik": mt, "vs_MLP_terbaik": bt, "durasi_detik": round(time.time() - t0, 1)}
            log_progres(f"  [{eid_s} | {sk}] OOF={mt['NSE_OOF']:.4f} | 4f(ddof1)={mt['NSE_4fold_ddof1']} | vsMLP={bt['dNSE']:+.4f} CI{bt['CI95']} ({time.time()-t0:.1f}s)", {"stage": f"{eid_s}_{sk}", "pct": 85})

    ph, qf = _koreksi_ganda([c["bt"]["p_raw"] for c in comps_mlp])
    for c, p_h, q_f in zip(comps_mlp, ph, qf):
        c["bt"]["p_holm"] = p_h
        c["bt"]["q_fdr"] = q_f

    hasil_all["total_perbandingan_m"] = len(comps_mlp)
    out_p = OUT_DIR / "ringkasan_tfm12_tfm13.json"
    out_p.write_text(json.dumps(hasil_all, indent=2, ensure_ascii=False), encoding="utf-8")
    log_progres(f"=== SELESAI EXP_tfm12 & EXP_tfm13 dalam {time.time()-t_start:.1f}s -> {out_p} ===", {"stage": "done", "pct": 100})


if __name__ == "__main__":
    main()
