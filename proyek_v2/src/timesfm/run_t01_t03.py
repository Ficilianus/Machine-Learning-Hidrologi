"""
Eksekutor T01, T02, T03 (TimesFM 2.5) — Skenario A & B, Nested Context {64,128,256,512,1024}
=============================================================================================
- T01: TimesFM 2.5 univariat zero-shot (batch_size=32, lolos uji invariansi 0.000000).
- T02: T01 dengan log1p(debit) (batch_size=32, lolos uji invariansi 0.000000).
- T03: TimesFM 2.5 + XReg (batch_size=1 WAJIB krn uji batch gagal; kovariat dinamis kalender + hujan lag-1).
- Pemilihan panjang konteks strictly NESTED pada inner validation split (82/18 kronologis, gap=3) tiap fold.
- Menyimpan OOF + kuantil ke `proyek_v2/results/timesfm/oof/`.
- TIDAK mengubah berkas, registry, atau hasil FS4 v2 lama.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

ROOT_V2 = Path(__file__).resolve().parent.parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok2_kompetisi import _split_inner_kronologis, bangun_fitur_fs
from src.data_pipeline import buat_4fold_rolling_origin
from src.langkah2_3_blok1_das import muat_data_dengan_hujan_das
from src.metrics import hitung_nse
from src.timesfm.uji_batch_dan_kebocoran import muat_tabel_lengkap, siapkan_input_satu

OUT_DIR = ROOT_V2 / "results" / "timesfm"
OOF_DIR = OUT_DIR / "oof"
CACHE_DIR = OUT_DIR / "cache_ctx"
OOF_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CTX_LIST = [64, 128, 256, 512, 1024]


def ambil_fold_dan_tanggal_resmi(cfg: Dict[str, Any], skenario: str) -> Tuple[pd.DataFrame, List[Tuple[int, pd.DatetimeIndex, pd.DatetimeIndex]]]:
    """
    Mengembalikan (df_lengkap, list of (fold_id, inner_val_dates, outer_val_dates))
    menggunakan HARI UJI YANG PERSIS SAMA dengan EXP_part98 (FS2).
    """
    df_h = muat_data_dengan_hujan_das(cfg, skenario, include_pda_2014=False)
    df_fs2, _ = bangun_fitur_fs(df_h, "FS2", jendela=7)
    folds = buat_4fold_rolling_origin(df_fs2, cfg)
    fold_dates = []
    for fid, ftr, fva in folds:
        _, idx_iva = _split_inner_kronologis(len(ftr), gap=3, frac_train=0.82)
        inner_dates = pd.DatetimeIndex(ftr["tanggal"].iloc[idx_iva])
        outer_dates = pd.DatetimeIndex(fva["tanggal"])
        fold_dates.append((fid, inner_dates, outer_dates))

    # Verifikasi 100% cocok dengan EXP_part98_oof
    ref_oof = pd.read_parquet(ROOT_V2 / "results" / "pred" / f"EXP_part98_oof_{skenario}.parquet")
    all_outer = pd.DatetimeIndex(np.concatenate([o.values for _, _, o in fold_dates]))
    assert len(all_outer) == len(ref_oof), f"Jumlah hari uji beda: {len(all_outer)} vs {len(ref_oof)}"
    assert (all_outer.values == pd.to_datetime(ref_oof["tanggal"]).values).all(), "Tanggal uji tidak identik!"

    df_full = muat_tabel_lengkap(cfg, skenario)
    return df_full, fold_dates


def prediksi_t01_t02_untuk_tanggal(
    tfm25: Any,
    df_full: pd.DataFrame,
    dates: pd.DatetimeIndex,
    ctx_len: int,
    mid: str,
) -> Tuple[pd.DataFrame, int]:
    """Prediksi batch_size=32 untuk T01/T02 pada daftar tanggal unik."""
    date_to_idx = {pd.Timestamp(t): int(i) for i, t in enumerate(df_full["tanggal"])}
    idxs = [date_to_idx[pd.Timestamp(t)] for t in dates]
    items = [siapkan_input_satu(df_full, i, ctx_len, mid) for i in idxs]
    n_trunc = sum(1 for it in items if it["terpotong"])
    inps = [it["q"] for it in items]

    pt_all, qt_all = [], []
    bs = 32
    for i in range(0, len(inps), bs):
        pt, qt = tfm25.forecast(horizon=1, inputs=inps[i : i + bs])
        pt_all.append(np.asarray(pt)[:, 0])
        qt_all.append(np.asarray(qt)[:, 0, :])  # (b, 10) [mean, q10..q90]
    pred = np.concatenate(pt_all).astype(np.float64)
    qts = np.concatenate(qt_all, axis=0).astype(np.float64)

    if mid == "T02":
        pred = np.maximum(np.expm1(np.clip(pred, -2.0, 10.0)), 0.0)
        qts = np.maximum(np.expm1(np.clip(qts, -2.0, 10.0)), 0.0)
    else:
        pred = np.maximum(pred, 0.0)
        qts = np.maximum(qts, 0.0)

    obs = np.array([float(df_full["debit_target"].iloc[i + 1]) for i in idxs], dtype=np.float64)
    out = pd.DataFrame({"tanggal": dates, "obs_h1": obs, "pred_h1": pred})
    for k in range(1, min(10, qts.shape[1])):
        out[f"q{k*10}"] = qts[:, k]
    return out, n_trunc


def prediksi_t03_untuk_tanggal(
    tfm25: Any,
    df_full: pd.DataFrame,
    dates: pd.DatetimeIndex,
    ctx_len: int,
) -> Tuple[pd.DataFrame, int]:
    """Prediksi batch_size=1 (WAJIB) untuk T03 XReg pada daftar tanggal unik."""
    date_to_idx = {pd.Timestamp(t): int(i) for i, t in enumerate(df_full["tanggal"])}
    idxs = [date_to_idx[pd.Timestamp(t)] for t in dates]
    preds = []
    n_trunc = 0
    for idx in idxs:
        it = siapkan_input_satu(df_full, idx, ctx_len, "T03")
        if it["terpotong"]:
            n_trunc += 1
        pt, _ = tfm25.forecast_with_covariates(
            inputs=[it["q"]],
            dynamic_numerical_covariates={k: [v] for k, v in it["dyn"].items()},
            xreg_mode="xreg + timesfm",
            ridge=1.0,
            normalize_xreg_target_per_input=True,
        )
        preds.append(max(float(np.asarray(pt)[0, 0]), 0.0))
    obs = np.array([float(df_full["debit_target"].iloc[i + 1]) for i in idxs], dtype=np.float64)
    out = pd.DataFrame({"tanggal": dates, "obs_h1": obs, "pred_h1": np.array(preds, dtype=np.float64)})
    return out, n_trunc


def jalankan_nested_dari_cache(
    mid: str,
    sk: str,
    fold_dates: List[Tuple[int, pd.DatetimeIndex, pd.DatetimeIndex]],
    cache_per_ctx: Dict[int, pd.DataFrame],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    oof_parts = []
    ctx_terpilih = {}
    for fid, inner_d, outer_d in fold_dates:
        best_c, best_nse = CTX_LIST[0], -1e9
        skor_inner = {}
        for c in CTX_LIST:
            dfc = cache_per_ctx[c]
            sub = dfc[dfc["tanggal"].isin(inner_d)]
            nse_i = float(hitung_nse(sub["obs_h1"].to_numpy(), sub["pred_h1"].to_numpy()))
            skor_inner[str(c)] = round(nse_i, 4)
            if nse_i > best_nse:
                best_nse, best_c = nse_i, c
        ctx_terpilih[f"fold_{fid}"] = {"context_terpilih": best_c, "nse_inner_terbaik": round(best_nse, 4), "semua_inner": skor_inner}
        sub_out = cache_per_ctx[best_c][cache_per_ctx[best_c]["tanggal"].isin(outer_d)].copy()
        sub_out = sub_out.set_index("tanggal").loc[outer_d].reset_index()
        sub_out["fold"] = fid
        sub_out["context_terpilih"] = best_c
        oof_parts.append(sub_out)
    df_oof = pd.concat(oof_parts, ignore_index=True)
    df_oof.to_parquet(OOF_DIR / f"{mid}_oof_{sk}.parquet", index=False)
    return df_oof, ctx_terpilih


def main() -> None:
    import timesfm

    t_all = time.time()
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    df_a, folds_a = ambil_fold_dan_tanggal_resmi(cfg, "A")
    df_b, folds_b = ambil_fold_dan_tanggal_resmi(cfg, "B")

    # Gabungkan semua tanggal unik (inner_val U outer_val)
    uniq_dates_a = pd.DatetimeIndex(sorted(set(np.concatenate([i.values for _, i, _ in folds_a] + [o.values for _, _, o in folds_a]))))
    uniq_dates_b = pd.DatetimeIndex(sorted(set(np.concatenate([i.values for _, i, _ in folds_b] + [o.values for _, _, o in folds_b]))))
    print(f"Unique dates (inner U outer): A={len(uniq_dates_a)}, B={len(uniq_dates_b)}", flush=True)

    tfm25 = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    meta_log: Dict[str, Any] = {"truncation_counts": {}, "nested_selection": {}}

    # --- T01 & T02 (univariat debit, identik A & B) ---
    for mid in ("T01", "T02"):
        t0 = time.time()
        cache_ctx: Dict[int, pd.DataFrame] = {}
        trunc_info = {}
        for c in CTX_LIST:
            cp = CACHE_DIR / f"{mid}_A_ctx{c}.parquet"
            if cp.exists():
                cache_ctx[c] = pd.read_parquet(cp)
                trunc_info[str(c)] = "cached"
            else:
                tfm25.compile(timesfm.ForecastConfig(
                    max_context=c, max_horizon=1, per_core_batch_size=32,
                    normalize_inputs=True, use_continuous_quantile_head=True,
                    infer_is_positive=True, fix_quantile_crossing=True, return_backcast=False,
                ))
                dfc, n_tr = prediksi_t01_t02_untuk_tanggal(tfm25, df_a, uniq_dates_a, c, mid)
                dfc.to_parquet(cp, index=False)
                cache_ctx[c] = dfc
                trunc_info[str(c)] = n_tr
        meta_log["truncation_counts"][mid] = trunc_info
        for sk, fds in [("A", folds_a), ("B", folds_b)]:
            df_oof, sel = jalankan_nested_dari_cache(mid, sk, fds, cache_ctx)
            meta_log["nested_selection"][f"{mid}_{sk}"] = sel
            nse_oof = hitung_nse(df_oof["obs_h1"].to_numpy(), df_oof["pred_h1"].to_numpy())
            print(f"  [{mid} | {sk}] Selesai ({time.time()-t0:.1f}s) | NSE_OOF={nse_oof:.4f} | ctx={[sel[f'fold_{k}']['context_terpilih'] for k in range(1,5)]}", flush=True)

    # --- T03 (TimesFM 2.5 + XReg, batch_size=1, terpisah untuk A & B) ---
    # Optimasi nested: hitung semua 5 ctx pada inner_val saja, lalu ctx terpilih pada outer_val!
    for sk, df_sk, fds in [("A", df_a, folds_a), ("B", df_b, folds_b)]:
        t0 = time.time()
        oof_p = OOF_DIR / f"T03_oof_{sk}.parquet"
        if oof_p.exists():
            print(f"  [T03 | {sk}] Sudah ada -> dilewati.", flush=True)
            continue

        inner_uniq = pd.DatetimeIndex(sorted(set(np.concatenate([i.values for _, i, _ in fds]))))
        cache_inner: Dict[int, pd.DataFrame] = {}
        trunc_info = {}
        for c in CTX_LIST:
            cp = CACHE_DIR / f"T03_{sk}_inner_ctx{c}.parquet"
            if cp.exists():
                cache_inner[c] = pd.read_parquet(cp)
                trunc_info[f"inner_{c}"] = "cached"
            else:
                tfm25.compile(timesfm.ForecastConfig(
                    max_context=c, max_horizon=1, per_core_batch_size=1,
                    normalize_inputs=True, use_continuous_quantile_head=True,
                    infer_is_positive=True, fix_quantile_crossing=True, return_backcast=True,
                ))
                dfc, n_tr = prediksi_t03_untuk_tanggal(tfm25, df_sk, inner_uniq, c)
                dfc.to_parquet(cp, index=False)
                cache_inner[c] = dfc
                trunc_info[f"inner_{c}"] = n_tr
                print(f"    [T03 | {sk}] inner ctx={c} selesai ({len(inner_uniq)} hari, trunc={n_tr})", flush=True)

        # Pilih ctx terbaik per fold dari inner_val, lalu hitung outer_val hanya untuk ctx terpilih
        sel = {}
        oof_parts = []
        cache_outer: Dict[int, pd.DataFrame] = {}
        for fid, inner_d, outer_d in fds:
            best_c, best_nse = CTX_LIST[0], -1e9
            skor_i = {}
            for c in CTX_LIST:
                sub = cache_inner[c][cache_inner[c]["tanggal"].isin(inner_d)]
                nse_i = float(hitung_nse(sub["obs_h1"].to_numpy(), sub["pred_h1"].to_numpy()))
                skor_i[str(c)] = round(nse_i, 4)
                if nse_i > best_nse:
                    best_nse, best_c = nse_i, c
            sel[f"fold_{fid}"] = {"context_terpilih": best_c, "nse_inner_terbaik": round(best_nse, 4), "semua_inner": skor_i}

            # Cek tanggal outer yang belum ada di cache_inner[best_c]
            already = cache_inner[best_c]
            missing_d = pd.DatetimeIndex([d for d in outer_d if d not in set(already["tanggal"])])
            if len(missing_d) > 0:
                cp_out = CACHE_DIR / f"T03_{sk}_fold{fid}_outer_ctx{best_c}.parquet"
                if cp_out.exists():
                    df_miss = pd.read_parquet(cp_out)
                else:
                    tfm25.compile(timesfm.ForecastConfig(
                        max_context=best_c, max_horizon=1, per_core_batch_size=1,
                        normalize_inputs=True, use_continuous_quantile_head=True,
                        infer_is_positive=True, fix_quantile_crossing=True, return_backcast=True,
                    ))
                    df_miss, n_tr = prediksi_t03_untuk_tanggal(tfm25, df_sk, missing_d, best_c)
                    df_miss.to_parquet(cp_out, index=False)
                    trunc_info[f"outer_f{fid}_c{best_c}"] = n_tr
                df_comb = pd.concat([already, df_miss], ignore_index=True).drop_duplicates("tanggal")
            else:
                df_comb = already

            sub_out = df_comb[df_comb["tanggal"].isin(outer_d)].set_index("tanggal").loc[outer_d].reset_index()
            sub_out["fold"] = fid
            sub_out["context_terpilih"] = best_c
            oof_parts.append(sub_out)

        df_oof = pd.concat(oof_parts, ignore_index=True)
        df_oof.to_parquet(oof_p, index=False)
        meta_log["truncation_counts"][f"T03_{sk}"] = trunc_info
        meta_log["nested_selection"][f"T03_{sk}"] = sel
        nse_oof = hitung_nse(df_oof["obs_h1"].to_numpy(), df_oof["pred_h1"].to_numpy())
        print(f"  [T03 | {sk}] Selesai ({time.time()-t0:.1f}s) | NSE_OOF={nse_oof:.4f} | ctx={[sel[f'fold_{k}']['context_terpilih'] for k in range(1,5)]}", flush=True)

    (OUT_DIR / "meta_t01_t03.json").write_text(json.dumps(meta_log, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== T01-T03 SELESAI dalam {time.time()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
