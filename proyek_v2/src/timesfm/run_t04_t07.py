"""
Eksekutor T04, T05, T06, T07 (TimesFM 3.0) — Skenario A & B, Batch Size 1 (WAJIB), Nested Context
==================================================================================================
- T04: TimesFM 3.0 univariat (debit saja, identik A & B).
- T05: TimesFM 3.0 + hujan IMERG (past-only: hujan_ffill, hujan_max_sel_ffill).
- T06: T05 + ERA5-Land v2 (past-only: + era5_swvl1..3, era5_et, era5_pet).
- T07: T06 + kalender (past-future: sin_doy, cos_doy, ind_musim_hujan).
- Batch size = 1 WAJIB karena uji invariansi batch TimesFM 3.0 gagal (>1e-4).
- Pemilihan konteks {64, 128, 256, 512, 1024} strictly NESTED pada inner_val tiap fold.
- Resumable penuh per (model, skenario, ctx) di `proyek_v2/results/timesfm/cache_ctx/`.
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

ROOT_V2 = Path(__file__).resolve().parent.parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.metrics import hitung_nse
from src.timesfm.run_t01_t03 import CACHE_DIR, CTX_LIST, OOF_DIR, OUT_DIR, ambil_fold_dan_tanggal_resmi
from src.timesfm.uji_batch_dan_kebocoran import siapkan_input_satu


def prediksi_tfm3_untuk_tanggal(
    tfm3: Any,
    df_full: pd.DataFrame,
    dates: pd.DatetimeIndex,
    ctx_len: int,
    mid: str,
) -> Tuple[pd.DataFrame, int]:
    """Prediksi batch_size=1 (WAJIB) untuk T04..T07, menyimpan point + 9 kuantil."""
    date_to_idx = {pd.Timestamp(t): int(i) for i, t in enumerate(df_full["tanggal"])}
    idxs = [date_to_idx[pd.Timestamp(t)] for t in dates]
    preds = []
    qts = []
    n_trunc = 0
    for idx in idxs:
        it = siapkan_input_satu(df_full, idx, ctx_len, mid)
        if it["terpotong"]:
            n_trunc += 1
        o = tfm3.predict(
            context=it["q"],
            horizon=1,
            past_only_covariates=it.get("po"),
            past_future_covariates=it.get("pf"),
            return_quantiles=True,
            make_positive=True,
            sort_quantiles=True,
            use_znorm=False,
        )
        preds.append(max(float(o.forecast[0]), 0.0))
        if getattr(o, "quantiles", None) is not None:
            q_arr = np.asarray(o.quantiles, dtype=np.float64)
            q_row = q_arr[0] if q_arr.ndim == 2 else q_arr
            qts.append(np.maximum(q_row, 0.0))
        else:
            qts.append(np.full(9, np.nan))
    obs = np.array([float(df_full["debit_target"].iloc[i + 1]) for i in idxs], dtype=np.float64)
    out = pd.DataFrame({"tanggal": dates, "obs_h1": obs, "pred_h1": np.array(preds, dtype=np.float64)})
    q_mat = np.vstack(qts)
    for k in range(q_mat.shape[1]):
        out[f"q{(k+1)*10}"] = q_mat[:, k]
    return out, n_trunc


def jalankan_satu_model_tfm3(
    tfm3: Any,
    mid: str,
    sk: str,
    df_sk: pd.DataFrame,
    fds: List[Tuple[int, pd.DatetimeIndex, pd.DatetimeIndex]],
    meta_log: Dict[str, Any],
) -> None:
    t0 = time.time()
    oof_p = OOF_DIR / f"{mid}_oof_{sk}.parquet"
    if oof_p.exists():
        df_ex = pd.read_parquet(oof_p)
        print(f"  [{mid} | {sk}] Sudah ada -> NSE_OOF={hitung_nse(df_ex['obs_h1'].to_numpy(), df_ex['pred_h1'].to_numpy()):.4f}", flush=True)
        return

    inner_uniq = pd.DatetimeIndex(sorted(set(np.concatenate([i.values for _, i, _ in fds]))))
    cache_inner: Dict[int, pd.DataFrame] = {}
    trunc_info: Dict[str, Any] = {}
    for c in CTX_LIST:
        cp = CACHE_DIR / f"{mid}_{sk}_inner_ctx{c}.parquet"
        if cp.exists():
            cache_inner[c] = pd.read_parquet(cp)
            trunc_info[f"inner_{c}"] = "cached"
        else:
            tc = time.time()
            dfc, n_tr = prediksi_tfm3_untuk_tanggal(tfm3, df_sk, inner_uniq, c, mid)
            dfc.to_parquet(cp, index=False)
            cache_inner[c] = dfc
            trunc_info[f"inner_{c}"] = n_tr
            print(f"    [{mid} | {sk}] inner ctx={c} selesai ({len(inner_uniq)} hari, trunc={n_tr}, {time.time()-tc:.1f}s)", flush=True)

    sel = {}
    oof_parts = []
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

        already = cache_inner[best_c]
        missing_d = pd.DatetimeIndex([d for d in outer_d if d not in set(already["tanggal"])])
        if len(missing_d) > 0:
            cp_out = CACHE_DIR / f"{mid}_{sk}_fold{fid}_outer_ctx{best_c}.parquet"
            if cp_out.exists():
                df_miss = pd.read_parquet(cp_out)
            else:
                df_miss, n_tr = prediksi_tfm3_untuk_tanggal(tfm3, df_sk, missing_d, best_c, mid)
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
    meta_log["truncation_counts"][f"{mid}_{sk}"] = trunc_info
    meta_log["nested_selection"][f"{mid}_{sk}"] = sel
    nse_oof = hitung_nse(df_oof["obs_h1"].to_numpy(), df_oof["pred_h1"].to_numpy())
    print(f"  [{mid} | {sk}] Selesai ({time.time()-t0:.1f}s) | NSE_OOF={nse_oof:.4f} | ctx={[sel[f'fold_{k}']['context_terpilih'] for k in range(1,5)]}", flush=True)


def main() -> None:
    import timesfm

    t_all = time.time()
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    df_a, folds_a = ambil_fold_dan_tanggal_resmi(cfg, "A")
    df_b, folds_b = ambil_fold_dan_tanggal_resmi(cfg, "B")

    meta_p = OUT_DIR / "meta_t04_t07.json"
    meta_log: Dict[str, Any] = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {"truncation_counts": {}, "nested_selection": {}}

    tfm3 = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch")

    # T04: univariat debit -> A dan B identik, hitung sekali pada A lalu salin untuk B
    jalankan_satu_model_tfm3(tfm3, "T04", "A", df_a, folds_a, meta_log)
    oof_t4_a = pd.read_parquet(OOF_DIR / "T04_oof_A.parquet")
    oof_t4_a.to_parquet(OOF_DIR / "T04_oof_B.parquet", index=False)
    if "T04_A" in meta_log["nested_selection"]:
        meta_log["nested_selection"]["T04_B"] = meta_log["nested_selection"]["T04_A"]
    meta_p.write_text(json.dumps(meta_log, indent=2, ensure_ascii=False), encoding="utf-8")

    # T05, T06, T07: terpisah untuk Skenario A & B
    for mid in ("T05", "T06", "T07"):
        for sk, df_sk, fds in [("A", df_a, folds_a), ("B", df_b, folds_b)]:
            jalankan_satu_model_tfm3(tfm3, mid, sk, df_sk, fds, meta_log)
            meta_p.write_text(json.dumps(meta_log, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== T04-T07 SELESAI dalam {time.time()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
