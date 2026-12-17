"""
Perbaikan EXP_tfm13 (Stacking OOF TimesFM 2.5 + Fitur Hujan/Musim FS2)
======================================================================
Perbaikan atas diagnosis bug sebelumnya:
- Sebelumnya `EXP_tfm13` hanya memiliki 238 baris latih di Fold 1 (mulai 2017-02-02) karena cache
  belum mencakup 2013 & 2015-2016 (~1.100 baris banjir hilang), dan fitur mentah m3/s menyebabkan
  ekstrapolasi pada target log_rasio.
- Di sini: hitung prediksi zero-shot T01 (TimesFM 2.5, batch_size=32, kausal murni) untuk SEMUA
  baris 2013 & 2015-2021, selaraskan fitur ke skala log-rasio `log(t01_pred/debit_t)` & lebar
  kuantil `log(t01_q90/t01_q10)` + FS2, dan latih Ridge/CatBoost nested pada baris latih IDENTIK FS2!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
import yaml
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT_V2 = Path(__file__).resolve().parent.parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok2_kompetisi import TCOLS, _decode_target, _encode_target, _split_inner_kronologis, bangun_fitur_fs
from src.data_pipeline import buat_4fold_rolling_origin
from src.langkah2_3_blok1_das import _bootstrap_delta_dan_p, muat_data_dengan_hujan_das
from src.metrics import hitung_nse
from src.timesfm.run_t01_t03 import prediksi_t01_t02_untuk_tanggal
from src.timesfm.uji_batch_dan_kebocoran import muat_tabel_lengkap
from src.lanjutan.run_tfm12_tfm13_aman import OUT_DIR, PRED_DIR, PRED_OLD, hitung_metrik_penuh, log_progres


def main() -> None:
    import timesfm

    t0 = time.time()
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    log_progres("=== BANNER: EXP_tfm13_fix (Stacking TimesFM 2.5 Penuh 2013-2021 + FS2) ===")
    df_full_a = muat_tabel_lengkap(cfg, "A")
    df_h_a = muat_data_dengan_hujan_das(cfg, "A", include_pda_2014=False)
    df_fs2_a, _ = bangun_fitur_fs(df_h_a, "FS2", jendela=7)
    all_dates = pd.DatetimeIndex(df_fs2_a["tanggal"])

    # Hitung T01 zero-shot (univariat debit -> identik A & B) untuk semua 3.215 tanggal (ctx=512, bs=32)
    t01_full_p = OUT_DIR / "t01_zeroshot_full_2013_2022.parquet"
    if t01_full_p.exists():
        df_t01_all = pd.read_parquet(t01_full_p)
    else:
        tfm25 = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
        tfm25.compile(timesfm.ForecastConfig(
            max_context=512, max_horizon=1, per_core_batch_size=32,
            normalize_inputs=True, use_continuous_quantile_head=True,
            infer_is_positive=True, fix_quantile_crossing=True, return_backcast=False,
        ))
        df_t01_all, n_tr = prediksi_t01_t02_untuk_tanggal(tfm25, df_full_a, all_dates, 512, "T01")
        df_t01_all.to_parquet(t01_full_p, index=False)
        del tfm25
        torch.cuda.empty_cache()
        log_progres(f"  [T01 Full] {len(df_t01_all)} hari selesai (trunc={n_tr}, {time.time()-t0:.1f}s)")

    df_t01_all["tanggal"] = pd.to_datetime(df_t01_all["tanggal"])
    hasil: Dict[str, Any] = {"Skenario_A": {}, "Skenario_B": {}, "n_baris_latih_per_fold": {}}

    for sk in ("A", "B"):
        df_h = muat_data_dengan_hujan_das(cfg, sk, include_pda_2014=False)
        df_fs2, feats_fs2 = bangun_fitur_fs(df_h, "FS2", jendela=7)
        df_m = pd.merge(df_fs2, df_t01_all[["tanggal", "pred_h1", "q10", "q50", "q90"]], on="tanggal", how="inner")
        # Fitur TimesFM selaras skala log-rasio + lebar ketidakpastian
        q_cur = np.maximum(df_m["debit_t"].to_numpy(dtype=np.float64), 1e-3)
        df_m["t01_log_rasio"] = np.log(np.maximum(df_m["pred_h1"].to_numpy(), 1e-3) / q_cur).astype(np.float32)
        df_m["t01_q50_log_rasio"] = np.log(np.maximum(df_m["q50"].to_numpy(), 1e-3) / q_cur).astype(np.float32)
        df_m["t01_iqr_log"] = np.log(np.maximum(df_m["q90"].to_numpy(), 1e-3) / np.maximum(df_m["q10"].to_numpy(), 1e-3)).astype(np.float32)
        df_m["t01_diff"] = (df_m["pred_h1"].to_numpy() - q_cur).astype(np.float32)
        feats_stk = list(feats_fs2) + ["t01_log_rasio", "t01_q50_log_rasio", "t01_iqr_log", "t01_diff"]

        folds = buat_4fold_rolling_origin(df_m, cfg)
        hasil["n_baris_latih_per_fold"][sk] = {f"fold_{fid}": int(len(ftr)) for fid, ftr, _ in folds}

        ref_mlp_p = PRED_OLD / ("EXP_part39_v2_FS4_oof_A.parquet" if sk == "A" else "EXP_part98_oof_B.parquet")
        df_ref = pd.read_parquet(ref_mlp_p)[["tanggal", "obs_h1", "pred_h1"]]
        df_ref["tanggal"] = pd.to_datetime(df_ref["tanggal"])

        for mdl_s, eid, tgt in [("Ridge", "EXP_tfm13_fix_Ridge", "log_rasio"), ("CatBoost", "EXP_tfm13_fix_CatBoost", "log_Q")]:
            t1 = time.time()
            oof_rows = []
            for fid, ftr, fva in folds:
                Xtr, Xva = ftr[feats_stk].to_numpy(dtype=np.float32), fva[feats_stk].to_numpy(dtype=np.float32)
                qtr, qva = ftr["debit_t"].to_numpy(), fva["debit_t"].to_numpy()
                ytr, yva = ftr[TCOLS].to_numpy(), fva[TCOLS].to_numpy()
                ytr_t = _encode_target(ytr, qtr, tgt)
                idx1, idx2 = _split_inner_kronologis(len(ftr), gap=3, frac_train=0.82)

                if mdl_s == "Ridge":
                    sc_i = StandardScaler()
                    X1s, X2s = sc_i.fit_transform(Xtr[idx1]), sc_i.transform(Xtr[idx2])
                    best_a, best_s = 50.0, -1e9
                    for a in (10.0, 50.0, 200.0):
                        p2 = _decode_target(Ridge(alpha=a).fit(X1s, ytr_t[idx1]).predict(X2s), qtr[idx2], tgt)
                        s_i = hitung_nse(ytr[idx2, 0], p2[:, 0])
                        if s_i > best_s:
                            best_s, best_a = s_i, a
                    sc_f = StandardScaler()
                    pv = _decode_target(Ridge(alpha=best_a).fit(sc_f.fit_transform(Xtr), ytr_t).predict(sc_f.transform(Xva)), qva, tgt)[:, 0]
                else:
                    cands = [{"iterations": 300, "depth": 4, "learning_rate": 0.04}, {"iterations": 350, "depth": 6, "learning_rate": 0.03}]
                    best_hp, best_s = cands[0], -1e9
                    for hp in cands:
                        mi = CatBoostRegressor(random_seed=42, thread_count=-1, verbose=0, allow_writing_files=False, **hp).fit(Xtr[idx1], ytr_t[idx1, 0])
                        p2 = _decode_target(mi.predict(Xtr[idx2]).reshape(-1, 1), qtr[idx2], tgt)[:, 0]
                        s_i = hitung_nse(ytr[idx2, 0], p2)
                        if s_i > best_s:
                            best_s, best_hp = s_i, hp
                    mf = CatBoostRegressor(random_seed=42, thread_count=-1, verbose=0, allow_writing_files=False, **best_hp).fit(Xtr, ytr_t[:, 0])
                    pv = _decode_target(mf.predict(Xva).reshape(-1, 1), qva, tgt)[:, 0]
                oof_rows.append(pd.DataFrame({"tanggal": fva["tanggal"].values, "obs_h1": yva[:, 0], "pred_h1": pv}))

            df_oof = pd.concat(oof_rows, ignore_index=True)
            df_oof.to_parquet(PRED_DIR / f"{eid}_oof_{sk}.parquet", index=False)
            mt = hitung_metrik_penuh(df_oof, cfg)
            mdf = pd.merge(df_oof, df_ref[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_ref"))
            bt = _bootstrap_delta_dan_p(mdf, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42)
            hasil[f"Skenario_{sk}"][eid] = {"metrik": mt, "vs_MLP_terbaik": bt, "durasi_detik": round(time.time() - t1, 1)}
            log_progres(f"  [{eid} | {sk}] OOF={mt['NSE_OOF']:.4f} | 4f(ddof1)={mt['NSE_4fold_ddof1']} | vsMLP={bt['dNSE']:+.4f} CI{bt['CI95']}")

    out_p = OUT_DIR / "ringkasan_tfm13_fix.json"
    out_p.write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")
    log_progres(f"=== EXP_tfm13_fix SELESAI -> {out_p} ===")


if __name__ == "__main__":
    main()
