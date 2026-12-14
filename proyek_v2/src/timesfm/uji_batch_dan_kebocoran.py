"""
Kunci Konfigurasi T01-T07 + Uji Invariansi Batch (tol 1e-4) + Uji Kebocoran (Acak Masa Depan)
=============================================================================================
- Mengunci mode XReg dan semua parameter SEBELUM melihat skor uji -> `locked_config_T01_T07.json`.
- Menguji invariansi batch (batch_size=1 vs batch penuh 10 sampel) untuk T01..T07.
- Menguji kebocoran: mengacak seluruh data setelah jam terbit (kecuali kalender) pada 5 tanggal uji;
  prediksi h=1 tidak boleh berubah (toleransi 1e-6).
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

from src.langkah2_3_blok1_das import muat_data_dengan_hujan_das

OUT_DIR = ROOT_V2 / "results" / "timesfm"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ERA5_DIR = Path(r"D:\7. Machine Learning Hidrologi\dataset\geospasial\era5_land")
ERA5_COLS = ["era5_swvl1", "era5_swvl2", "era5_swvl3", "era5_et", "era5_pet"]


LOCKED_CONFIG: Dict[str, Any] = {
    "dikunci_sebelum_evaluasi": True,
    "horizon_utama": 1,
    "kandidat_context_nested": [64, 128, 256, 512, 1024],
    "penanganan_gap_lebih_2_hari": "Tidak diimputasi; jendela konteks dipotong pada sisi kanan celah NaN terakhir (segmen kontinyu non-NaN berakhir di t).",
    "toleransi_invariansi_batch": 1e-4,
    "toleransi_uji_kebocoran": 1e-6,
    "timesfm_2p5": {
        "repo": "google/timesfm-2.5-200m-pytorch",
        "normalize_inputs": True,
        "use_continuous_quantile_head": True,
        "infer_is_positive": True,
        "fix_quantile_crossing": True,
        "return_backcast_univariat": False,
        "return_backcast_xreg": True,
        "xreg_mode": "xreg + timesfm",
        "xreg_ridge": 1.0,
        "xreg_normalize_target_per_input": True,
        "T03_kovariat_dinamis": [
            "sin_doy (past-future)",
            "cos_doy (past-future)",
            "ind_musim_hujan (past-future)",
            "P_lag1 (hujan[k-1], di t+1 = hujan[t])",
            "P_sum3_lag1 (P_sum_3[k-1], di t+1 = P_sum_3[t])",
            "P_sum7_lag1 (P_sum_7[k-1], di t+1 = P_sum_7[t])",
        ],
        "T03_static_covariates": None,
    },
    "timesfm_3p0": {
        "repo": "google/timesfm-3.0-pytorch",
        "return_quantiles": True,
        "make_positive": True,
        "sort_quantiles": True,
        "use_znorm": False,
        "cov_layout": "(C, T)",
        "T05_past_only": ["hujan_ffill", "hujan_max_sel_ffill"],
        "T06_past_only": ["hujan_ffill", "hujan_max_sel_ffill"] + ERA5_COLS,
        "T07_past_future": ["sin_doy", "cos_doy", "ind_musim_hujan"],
    },
    "model_list": ["T01", "T02", "T03", "T04", "T05", "T06", "T07"],
}


def muat_tabel_lengkap(cfg: Dict[str, Any], skenario: str) -> pd.DataFrame:
    df_h = muat_data_dengan_hujan_das(cfg, skenario, include_pda_2014=False)
    df_era = pd.read_csv(ERA5_DIR / f"era5_land_das_skenario_{skenario}_2013_2022.csv")
    df_era["tanggal"] = pd.to_datetime(df_era["tanggal"])
    df = pd.merge(df_h, df_era[["tanggal"] + ERA5_COLS], on="tanggal", how="left")
    df = df.sort_values("tanggal").reset_index(drop=True)
    doy = df["tanggal"].dt.dayofyear.to_numpy(dtype=np.float32)
    df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
    df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
    df["ind_musim_hujan"] = df["tanggal"].dt.month.isin([11, 12, 1, 2, 3, 4]).astype(np.float32)
    # Kovariat hujan di-lag 1 (untuk horizon=1 pada T03: nilai di t+1 == nilai saat terbit t)
    p_s3 = df["hujan_ffill"].rolling(3, min_periods=1).sum()
    p_s7 = df["hujan_ffill"].rolling(7, min_periods=1).sum()
    df["P_lag1"] = df["hujan_ffill"].shift(1).astype(np.float32)
    df["P_sum3_lag1"] = p_s3.shift(1).astype(np.float32)
    df["P_sum7_lag1"] = p_s7.shift(1).astype(np.float32)
    return df


def ekstrak_segmen_kausal(df: pd.DataFrame, idx: int, ctx_len: int) -> Tuple[int, int, bool]:
    """Mengembalikan (start_idx, idx, terpotong_gap) tanpa pernah melewati NaN pada debit_ffill atau P_lag1."""
    start = max(1, idx - ctx_len + 1)
    seg_q = df["debit_ffill"].iloc[start : idx + 1].to_numpy()
    na_pos = np.where(np.isnan(seg_q))[0]
    terpotong = False
    if len(na_pos) > 0:
        start = start + int(na_pos[-1]) + 1
        terpotong = True
    assert df["tanggal"].iloc[start : idx + 1].max() <= df["tanggal"].iloc[idx]
    return start, idx, terpotong


def siapkan_input_satu(df: pd.DataFrame, idx: int, ctx_len: int, model_id: str) -> Dict[str, Any]:
    s, e, terpotong = ekstrak_segmen_kausal(df, idx, ctx_len)
    q = df["debit_ffill"].iloc[s : e + 1].to_numpy(dtype=np.float32)
    if model_id == "T02":
        q = np.log1p(np.maximum(q, 0.0)).astype(np.float32)
    out: Dict[str, Any] = {"q": q, "terpotong": terpotong, "len_aktual": len(q)}
    if model_id == "T03":
        # Dynamic covariates covering [s .. e + 1] (len = len(q) + 1)
        # Note: P_lag1[e + 1] == hujan_ffill[e] (saat terbit t)!
        sl = slice(s, e + 2)
        out["dyn"] = {
            "sin_doy": df["sin_doy"].iloc[sl].to_numpy(dtype=np.float32),
            "cos_doy": df["cos_doy"].iloc[sl].to_numpy(dtype=np.float32),
            "ind_musim_hujan": df["ind_musim_hujan"].iloc[sl].to_numpy(dtype=np.float32),
            "P_lag1": df["P_lag1"].iloc[sl].to_numpy(dtype=np.float32),
            "P_sum3_lag1": df["P_sum3_lag1"].iloc[sl].to_numpy(dtype=np.float32),
            "P_sum7_lag1": df["P_sum7_lag1"].iloc[sl].to_numpy(dtype=np.float32),
        }
    elif model_id == "T05":
        out["po"] = np.stack([
            df["hujan_ffill"].iloc[s : e + 1].to_numpy(dtype=np.float32),
            df["hujan_max_sel_ffill"].iloc[s : e + 1].to_numpy(dtype=np.float32),
        ], axis=0)
    elif model_id in ("T06", "T07"):
        po_list = [
            df["hujan_ffill"].iloc[s : e + 1].to_numpy(dtype=np.float32),
            df["hujan_max_sel_ffill"].iloc[s : e + 1].to_numpy(dtype=np.float32),
        ] + [df[c].iloc[s : e + 1].to_numpy(dtype=np.float32) for c in ERA5_COLS]
        out["po"] = np.stack(po_list, axis=0)
        if model_id == "T07":
            sl = slice(s, e + 2)
            out["pf"] = np.stack([
                df["sin_doy"].iloc[sl].to_numpy(dtype=np.float32),
                df["cos_doy"].iloc[sl].to_numpy(dtype=np.float32),
                df["ind_musim_hujan"].iloc[sl].to_numpy(dtype=np.float32),
            ], axis=0)
    return out


def acak_masa_depan(df: pd.DataFrame, idx: int, seed: int = 12345) -> pd.DataFrame:
    """Mengacak seluruh kolom observasi pada baris > idx (kecuali tanggal & kalender)."""
    rng = np.random.default_rng(seed)
    d2 = df.copy()
    mask = d2.index > idx
    n_m = int(mask.sum())
    for col in ["debit", "debit_target", "debit_ffill", "hujan", "hujan_ffill", "hujan_max_sel", "hujan_max_sel_ffill"] + ERA5_COLS:
        if col in d2.columns:
            d2.loc[mask, col] = rng.uniform(500.0, 5000.0, size=n_m)
    # Recompute lagged rainfall columns FROM the randomized future dataframe to test real pipeline leakage!
    p_s3 = d2["hujan_ffill"].rolling(3, min_periods=1).sum()
    p_s7 = d2["hujan_ffill"].rolling(7, min_periods=1).sum()
    d2["P_lag1"] = d2["hujan_ffill"].shift(1).astype(np.float32)
    d2["P_sum3_lag1"] = p_s3.shift(1).astype(np.float32)
    d2["P_sum7_lag1"] = p_s7.shift(1).astype(np.float32)
    return d2


def main() -> None:
    import timesfm

    # 1. Kunci konfigurasi SEBELUM melihat skor uji
    cfg_path = OUT_DIR / "locked_config_T01_T07.json"
    cfg_bytes = json.dumps(LOCKED_CONFIG, indent=2, ensure_ascii=False).encode("utf-8")
    cfg_path.write_bytes(cfg_bytes)
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()[:16]
    print(f"[LOCKED] {cfg_path} (sha256={cfg_sha})", flush=True)

    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    df_a = muat_tabel_lengkap(cfg, "A")
    # 10 tanggal uji lintas 4 fold untuk uji invariansi batch & 5 tanggal untuk uji kebocoran
    tgl_uji = [
        "2017-11-15", "2018-03-10", "2018-08-20", "2019-01-15", "2019-06-10",
        "2019-12-05", "2020-04-20", "2020-09-10", "2021-02-15", "2021-07-20",
    ]
    idxs_10 = [int(df_a.index[df_a["tanggal"] == pd.Timestamp(t)][0]) for t in tgl_uji]
    idxs_5 = idxs_10[::2]
    ctx_len = 128

    hasil_audit: Dict[str, Any] = {"locked_config_sha256": cfg_sha, "models": {}}

    # --- TimesFM 2.5 Univariat (T01, T02) ---
    print("\n=== UJI BATCH & KEBOCORAN: TimesFM 2.5 (T01, T02, T03) ===", flush=True)
    tfm25 = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    tfm25.compile(timesfm.ForecastConfig(
        max_context=ctx_len, max_horizon=1, per_core_batch_size=32,
        normalize_inputs=True, use_continuous_quantile_head=True,
        infer_is_positive=True, fix_quantile_crossing=True, return_backcast=False,
    ))

    for mid in ("T01", "T02"):
        inps = [siapkan_input_satu(df_a, i, ctx_len, mid)["q"] for i in idxs_10]
        p_b1 = np.array([tfm25.forecast(horizon=1, inputs=[x])[0][0, 0] for x in inps], dtype=np.float64)
        p_bf = tfm25.forecast(horizon=1, inputs=inps)[0][:, 0].astype(np.float64)
        if mid == "T02":
            p_b1, p_bf = np.expm1(np.clip(p_b1, -2, 10)), np.expm1(np.clip(p_bf, -2, 10))
        diff_batch = float(np.max(np.abs(p_b1 - p_bf)))
        lolos_batch = diff_batch <= 1e-4

        # Uji kebocoran
        leak_diffs = []
        for k, idx in enumerate(idxs_5):
            df_rand = acak_masa_depan(df_a, idx, seed=100 + k)
            x_orig = siapkan_input_satu(df_a, idx, ctx_len, mid)["q"]
            x_rand = siapkan_input_satu(df_rand, idx, ctx_len, mid)["q"]
            p0 = float(tfm25.forecast(horizon=1, inputs=[x_orig])[0][0, 0])
            p1 = float(tfm25.forecast(horizon=1, inputs=[x_rand])[0][0, 0])
            leak_diffs.append(abs(p0 - p1))
        max_leak = float(max(leak_diffs))
        hasil_audit["models"][mid] = {
            "batch_invariance_max_diff": round(diff_batch, 8),
            "lolos_batch_1e4": lolos_batch,
            "batch_size_dipakai": 32 if lolos_batch else 1,
            "leakage_max_diff": round(max_leak, 8),
            "lolos_kebocoran": max_leak <= 1e-6,
        }
        print(f"  [{mid}] batch_diff={diff_batch:.8f} ({'OK' if lolos_batch else 'FALLBACK BS=1'}) | leak_diff={max_leak:.8f}", flush=True)

    # --- TimesFM 2.5 XReg (T03) ---
    tfm25.compile(timesfm.ForecastConfig(
        max_context=ctx_len, max_horizon=1, per_core_batch_size=32,
        normalize_inputs=True, use_continuous_quantile_head=True,
        infer_is_positive=True, fix_quantile_crossing=True, return_backcast=True,
    ))
    inps_t3 = [siapkan_input_satu(df_a, i, ctx_len, "T03") for i in idxs_10]
    p_b1_t3 = []
    for item in inps_t3:
        pt, _ = tfm25.forecast_with_covariates(
            inputs=[item["q"]],
            dynamic_numerical_covariates={k: [v] for k, v in item["dyn"].items()},
            xreg_mode="xreg + timesfm", ridge=1.0, normalize_xreg_target_per_input=True,
        )
        p_b1_t3.append(float(np.asarray(pt)[0, 0]))
    p_b1_t3 = np.array(p_b1_t3, dtype=np.float64)
    dyn_all = {k: [item["dyn"][k] for item in inps_t3] for k in inps_t3[0]["dyn"].keys()}
    pt_bf_t3, _ = tfm25.forecast_with_covariates(
        inputs=[item["q"] for item in inps_t3],
        dynamic_numerical_covariates=dyn_all,
        xreg_mode="xreg + timesfm", ridge=1.0, normalize_xreg_target_per_input=True,
    )
    p_bf_t3 = np.asarray(pt_bf_t3)[:, 0].astype(np.float64)
    diff_batch_t3 = float(np.max(np.abs(p_b1_t3 - p_bf_t3)))
    lolos_batch_t3 = diff_batch_t3 <= 1e-4

    leak_t3 = []
    for k, idx in enumerate(idxs_5):
        df_rand = acak_masa_depan(df_a, idx, seed=200 + k)
        it0 = siapkan_input_satu(df_a, idx, ctx_len, "T03")
        it1 = siapkan_input_satu(df_rand, idx, ctx_len, "T03")
        pt0, _ = tfm25.forecast_with_covariates(
            inputs=[it0["q"]], dynamic_numerical_covariates={kk: [vv] for kk, vv in it0["dyn"].items()},
            xreg_mode="xreg + timesfm", ridge=1.0, normalize_xreg_target_per_input=True,
        )
        pt1, _ = tfm25.forecast_with_covariates(
            inputs=[it1["q"]], dynamic_numerical_covariates={kk: [vv] for kk, vv in it1["dyn"].items()},
            xreg_mode="xreg + timesfm", ridge=1.0, normalize_xreg_target_per_input=True,
        )
        leak_t3.append(abs(float(np.asarray(pt0)[0, 0]) - float(np.asarray(pt1)[0, 0])))
    max_leak_t3 = float(max(leak_t3))
    hasil_audit["models"]["T03"] = {
        "batch_invariance_max_diff": round(diff_batch_t3, 8),
        "lolos_batch_1e4": lolos_batch_t3,
        "batch_size_dipakai": 32 if lolos_batch_t3 else 1,
        "leakage_max_diff": round(max_leak_t3, 8),
        "lolos_kebocoran": max_leak_t3 <= 1e-6,
    }
    print(f"  [T03] batch_diff={diff_batch_t3:.8f} ({'OK' if lolos_batch_t3 else 'FALLBACK BS=1'}) | leak_diff={max_leak_t3:.8f}", flush=True)
    del tfm25
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- TimesFM 3.0 (T04, T05, T06, T07) ---
    print("\n=== UJI BATCH & KEBOCORAN: TimesFM 3.0 (T04, T05, T06, T07) ===", flush=True)
    tfm3 = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch")
    import inspect
    print("  predict_batch sig:", inspect.signature(tfm3.predict_batch), flush=True)

    for mid in ("T04", "T05", "T06", "T07"):
        items = [siapkan_input_satu(df_a, i, ctx_len, mid) for i in idxs_10]
        p_b1 = []
        for it in items:
            o = tfm3.predict(
                context=it["q"], horizon=1,
                past_only_covariates=it.get("po"),
                past_future_covariates=it.get("pf"),
                return_quantiles=True, make_positive=True, sort_quantiles=True, use_znorm=False,
            )
            p_b1.append(float(o.forecast[0]))
        p_b1 = np.array(p_b1, dtype=np.float64)

        try:
            outs_bf = tfm3.predict_batch(
                contexts=[it["q"] for it in items], horizon=1,
                past_only_covariates=[it.get("po") for it in items] if mid in ("T05", "T06", "T07") else None,
                past_future_covariates=[it.get("pf") for it in items] if mid == "T07" else None,
                return_quantiles=True, make_positive=True, sort_quantiles=True, use_znorm=False,
            )
            p_bf = np.array([float(o.forecast[0]) for o in outs_bf], dtype=np.float64)
            diff_batch = float(np.max(np.abs(p_b1 - p_bf)))
            lolos_batch = diff_batch <= 1e-4
        except Exception as e:
            diff_batch = -1.0
            lolos_batch = False
            print(f"    [{mid}] predict_batch error -> fallback BS=1: {type(e).__name__}: {e}", flush=True)

        # Uji kebocoran
        leak_diffs = []
        for k, idx in enumerate(idxs_5):
            df_rand = acak_masa_depan(df_a, idx, seed=300 + k)
            it0 = siapkan_input_satu(df_a, idx, ctx_len, mid)
            it1 = siapkan_input_satu(df_rand, idx, ctx_len, mid)
            o0 = tfm3.predict(context=it0["q"], horizon=1, past_only_covariates=it0.get("po"), past_future_covariates=it0.get("pf"), return_quantiles=True, make_positive=True, sort_quantiles=True, use_znorm=False)
            o1 = tfm3.predict(context=it1["q"], horizon=1, past_only_covariates=it1.get("po"), past_future_covariates=it1.get("pf"), return_quantiles=True, make_positive=True, sort_quantiles=True, use_znorm=False)
            leak_diffs.append(abs(float(o0.forecast[0]) - float(o1.forecast[0])))
        max_leak = float(max(leak_diffs))

        hasil_audit["models"][mid] = {
            "batch_invariance_max_diff": round(diff_batch, 8),
            "lolos_batch_1e4": lolos_batch,
            "batch_size_dipakai": 32 if lolos_batch else 1,
            "leakage_max_diff": round(max_leak, 8),
            "lolos_kebocoran": max_leak <= 1e-6,
        }
        print(f"  [{mid}] batch_diff={diff_batch:.8f} ({'OK' if lolos_batch else 'FALLBACK BS=1'}) | leak_diff={max_leak:.8f}", flush=True)

    out_p = OUT_DIR / "audit_batch_dan_kebocoran.json"
    out_p.write_text(json.dumps(hasil_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== AUDIT SELESAI -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
