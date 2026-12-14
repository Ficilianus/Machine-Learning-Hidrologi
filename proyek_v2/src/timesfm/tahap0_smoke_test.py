"""
TAHAP 0 - AUDIT & SMOKE TEST 30 HARI (TimesFM 2.5 & TimesFM 3.0)
=================================================================
- TIDAK mengubah berkas, registry, atau hasil FS4 v2 lama.
- Semua keluaran disimpan hanya ke `proyek_v2/results/timesfm/`.
- Menguji API aktual TimesFM 2.5 (univariat + XReg) dan TimesFM 3.0 (univariat + past_only + past_future)
  pada 30 hari contoh (2018-09-01 s.d. 2018-09-30, akhir Fold 1 CV) dengan context=128, horizon=3.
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

ROOT_V2 = Path(__file__).resolve().parent.parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.langkah2_3_blok1_das import muat_data_dengan_hujan_das
from src.metrics import hitung_nse

OUT_DIR = ROOT_V2 / "results" / "timesfm"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ERA5_DIR = Path(r"D:\7. Machine Learning Hidrologi\dataset\geospasial\era5_land")


def main() -> None:
    import timesfm
    import importlib.metadata as md

    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 1. Muat data Skenario A (read-only) + ERA5 v2 Skenario A
    df_h = muat_data_dengan_hujan_das(cfg, "A", include_pda_2014=False)
    df_era = pd.read_csv(ERA5_DIR / "era5_land_das_skenario_A_2013_2022.csv")
    df_era["tanggal"] = pd.to_datetime(df_era["tanggal"])
    df = pd.merge(df_h, df_era[["tanggal", "era5_swvl1", "era5_et", "era5_pet"]], on="tanggal", how="left")
    df = df.sort_values("tanggal").reset_index(drop=True)

    # Fitur kalender (past-future sah)
    doy = df["tanggal"].dt.dayofyear.to_numpy(dtype=np.float32)
    df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)

    # Pilih 30 hari terakhir Fold 1 (2018-09-01 s.d. 2018-09-30)
    mask_30 = (df["tanggal"] >= pd.Timestamp("2018-09-01")) & (df["tanggal"] <= pd.Timestamp("2018-09-30"))
    idxs_30 = df.index[mask_30].tolist()
    assert len(idxs_30) == 30, f"Harus 30 hari, dapat {len(idxs_30)}"

    ctx_len = 128
    horizon = 3

    # Siapkan 30 jendela konteks kausal (hanya <= t)
    inputs_q = []
    obs_h1 = []
    dyn_sin, dyn_cos = [], []
    p_past_only = []
    era_past_only = []
    cal_past_future = []

    for idx in idxs_30:
        t_cur = df.loc[idx, "tanggal"]
        # Konteks: [idx - ctx_len + 1 .. idx] -> tanggal terakhir == t_cur <= issue_time
        sl_ctx = slice(idx - ctx_len + 1, idx + 1)
        assert df.loc[idx - ctx_len + 1 : idx, "tanggal"].max() <= t_cur
        q_ctx = df["debit_ffill"].iloc[sl_ctx].to_numpy(dtype=np.float32)
        inputs_q.append(q_ctx)
        obs_h1.append(float(df["debit_target"].iloc[idx + 1]))

        # Kalender past-future: [idx - ctx_len + 1 .. idx + horizon]
        sl_pf = slice(idx - ctx_len + 1, idx + 1 + horizon)
        s_pf = df["sin_doy"].iloc[sl_pf].to_numpy(dtype=np.float32)
        c_pf = df["cos_doy"].iloc[sl_pf].to_numpy(dtype=np.float32)
        dyn_sin.append(s_pf)
        dyn_cos.append(c_pf)
        cal_past_future.append(np.stack([s_pf, c_pf], axis=0))  # (2, ctx+h)

        # Past-only (hujan + ERA5): hanya [idx - ctx_len + 1 .. idx], TIDAK ADA t+1..t+3
        p_ctx = df["hujan_ffill"].iloc[sl_ctx].to_numpy(dtype=np.float32)
        sw_ctx = df["era5_swvl1"].iloc[sl_ctx].to_numpy(dtype=np.float32)
        et_ctx = df["era5_et"].iloc[sl_ctx].to_numpy(dtype=np.float32)
        pet_ctx = df["era5_pet"].iloc[sl_ctx].to_numpy(dtype=np.float32)
        p_past_only.append(p_ctx[None, :])  # (1, ctx)
        era_past_only.append(np.stack([p_ctx, sw_ctx, et_ctx, pet_ctx], axis=0))  # (4, ctx)

    obs_h1_arr = np.array(obs_h1, dtype=np.float64)
    laporan: Dict[str, Any] = {
        "lingkungan": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
            "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0,
            "timesfm_version": md.version("timesfm"),
            "peft_version": md.version("peft"),
            "huggingface_hub_version": md.version("huggingface_hub"),
            "transformers_version": md.version("transformers"),
        },
        "smoke_window": {"awal": "2018-09-01", "akhir": "2018-09-30", "n_hari": 30, "context": ctx_len, "horizon": horizon},
    }

    # 2. Smoke Test TimesFM 2.5 (PyTorch, Apache-2.0)
    print("=== SMOKE TEST 1: TimesFM 2.5 (google/timesfm-2.5-200m-pytorch) ===", flush=True)
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        tfm25 = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
        tfm25.compile(
            timesfm.ForecastConfig(
                max_context=ctx_len,
                max_horizon=horizon,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
                return_backcast=True,
            )
        )
        t_load = time.time() - t0
        t1 = time.time()
        pt25, qt25 = tfm25.forecast(horizon=horizon, inputs=inputs_q)
        t_inf = time.time() - t1

        # Uji XReg (kalender past-future + hujan_t sebagai static_numerical_covariates yang tersedia saat terbit)
        t2 = time.time()
        hujan_saat_terbit = [float(x[0, -1]) for x in p_past_only]
        pt25_xreg, qt25_xreg = tfm25.forecast_with_covariates(
            inputs=inputs_q,
            dynamic_numerical_covariates={"sin_doy": dyn_sin, "cos_doy": dyn_cos},
            static_numerical_covariates={"hujan_t": hujan_saat_terbit},
            xreg_mode="xreg + timesfm",
            ridge=1.0,
        )
        t_xreg = time.time() - t2
        peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0

        nse_25 = round(float(hitung_nse(obs_h1_arr, pt25[:, 0])), 4)
        nse_25_xreg = round(float(hitung_nse(obs_h1_arr, np.asarray(pt25_xreg)[:, 0])), 4)
        laporan["timesfm_2p5"] = {
            "status": "SUKSES",
            "repo": "google/timesfm-2.5-200m-pytorch",
            "lisensi": "Apache-2.0",
            "waktu_muat_detik": round(t_load, 2),
            "waktu_inferensi_30hari_detik": round(t_inf, 2),
            "waktu_xreg_30hari_detik": round(t_xreg, 2),
            "vram_peak_gb": peak_gb,
            "point_shape": list(np.asarray(pt25).shape),
            "quantile_shape": list(np.asarray(qt25).shape),
            "nan_count": int(np.isnan(pt25).sum()),
            "nse_h1_30hari_univariat": nse_25,
            "nse_h1_30hari_xreg": nse_25_xreg,
        }
        print(f"  [OK] 2.5 Univariat: shape={np.asarray(pt25).shape}, qt={np.asarray(qt25).shape}, VRAM={peak_gb} GB, t={t_inf:.2f}s, NSE30={nse_25}", flush=True)
        print(f"  [OK] 2.5 XReg     : shape={np.asarray(pt25_xreg).shape}, t={t_xreg:.2f}s, NSE30={nse_25_xreg}", flush=True)
        del tfm25
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        laporan["timesfm_2p5"] = {"status": "GAGAL", "error": f"{type(e).__name__}: {e}"}
        print(f"  [GAGAL] 2.5: {type(e).__name__}: {e}", flush=True)

    # 3. Smoke Test TimesFM 3.0 (PyTorch, Non-Commercial v1.0)
    print("\n=== SMOKE TEST 2: TimesFM 3.0 (google/timesfm-3.0-pytorch) ===", flush=True)
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        tfm3 = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch")
        t_load3 = time.time() - t0
        t1 = time.time()
        out3_uni = [tfm3.predict(context=q, horizon=horizon, return_quantiles=True, make_positive=True) for q in inputs_q]
        t_uni3 = time.time() - t1

        # Uji past_only_covariates + past_future_covariates (cek bentuk array pada 1 sampel dulu)
        t2 = time.time()
        # Cek apakah shape (C, T) atau (T, C) dengan membaca docstring / mencoba
        sample_po = era_past_only[0]  # (4, ctx)
        sample_pf = cal_past_future[0]  # (2, ctx+h)
        try:
            _ = tfm3.predict(context=inputs_q[0], horizon=horizon, past_only_covariates=sample_po, past_future_covariates=sample_pf, return_quantiles=True, make_positive=True)
            cov_layout = "(C, T)"
            out3_cov = [
                tfm3.predict(context=q, horizon=horizon, past_only_covariates=po, past_future_covariates=pf, return_quantiles=True, make_positive=True)
                for q, po, pf in zip(inputs_q, era_past_only, cal_past_future)
            ]
        except Exception:
            cov_layout = "(T, C)"
            out3_cov = [
                tfm3.predict(context=q, horizon=horizon, past_only_covariates=po.T, past_future_covariates=pf.T, return_quantiles=True, make_positive=True)
                for q, po, pf in zip(inputs_q, era_past_only, cal_past_future)
            ]
        t_cov3 = time.time() - t2
        peak_gb3 = round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0

        p3_uni = np.array([o.forecast[0] for o in out3_uni], dtype=np.float64)
        p3_cov = np.array([o.forecast[0] for o in out3_cov], dtype=np.float64)
        qt3_shape = list(np.asarray(out3_uni[0].quantiles).shape) if getattr(out3_uni[0], "quantiles", None) is not None else None

        laporan["timesfm_3p0"] = {
            "status": "SUKSES",
            "repo": "google/timesfm-3.0-pytorch",
            "lisensi": "timesfm-non-commercial-license-v1.0",
            "cov_layout_terverifikasi": cov_layout,
            "waktu_muat_detik": round(t_load3, 2),
            "waktu_univariat_30hari_detik": round(t_uni3, 2),
            "waktu_kovariat_30hari_detik": round(t_cov3, 2),
            "vram_peak_gb": peak_gb3,
            "forecast_attr": [a for a in dir(out3_uni[0]) if not a.startswith("_")],
            "quantile_shape_per_series": qt3_shape,
            "nse_h1_30hari_univariat": round(float(hitung_nse(obs_h1_arr, p3_uni)), 4),
            "nse_h1_30hari_past_only_dan_pf": round(float(hitung_nse(obs_h1_arr, p3_cov)), 4),
        }
        print(f"  [OK] 3.0 Univariat: VRAM={peak_gb3} GB, t={t_uni3:.2f}s, NSE30={laporan['timesfm_3p0']['nse_h1_30hari_univariat']}", flush=True)
        print(f"  [OK] 3.0 Kovariat ({cov_layout}): t={t_cov3:.2f}s, NSE30={laporan['timesfm_3p0']['nse_h1_30hari_past_only_dan_pf']}", flush=True)
    except Exception as e:
        laporan["timesfm_3p0"] = {"status": "GAGAL", "repo": "google/timesfm-3.0-pytorch", "error": f"{type(e).__name__}: {e}"}
        print(f"  [GAGAL] 3.0: {type(e).__name__}: {e}", flush=True)

    out_p = OUT_DIR / "tahap0_audit_smoke.json"
    out_p.write_text(json.dumps(laporan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== TAHAP 0 SELESAI -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
