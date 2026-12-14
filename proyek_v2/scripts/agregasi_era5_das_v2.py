"""
Agregasi Ulang ERA5-Land (2013-2022) Berbobot Poligon DAS SRTM 30m — Tanpa Bug Akumulasi & Tanpa t2m
====================================================================================================
Aturan ketat:
1. Bobot spasial: luas irisan sel grid ERA5-Land (0.1 deg) terhadap poligon DAS SRTM 30m (1.746,1 km2, EPSG:32748).
2. Variabel: HANYA swvl1, swvl2, swvl3 (sesaat, m3/m3) serta e (ET) & pev (PET) (akumulasi -> mm/hari positif).
   `t2m` DIHAPUS.
3. Penyelarasan waktu kausal (shift(0) pada training):
   - Skenario A (terbit 18:00 WIB hari t = 11:00 UTC hari t):
       * swvl1..3(t) = nilai sesaat tepat pada `t 11:00 UTC`
       * ET/PET(t)   = -1000 * [(val(t 00:00 UTC) - val(t-1 11:00 UTC)) + val(t 11:00 UTC)]
       * max_timestamp_used = t 11:00 UTC (== 18:00 WIB t, TIDAK ada timestamp setelah jam terbit!)
   - Skenario B (terbit 07:00 WIB hari t+1 = 00:00 UTC hari t+1):
       * swvl1..3(t) = nilai sesaat tepat pada `t+1 00:00 UTC`
       * ET/PET(t)   = -1000 * val(t+1 00:00 UTC)
       * max_timestamp_used = t+1 00:00 UTC (== 07:00 WIB t+1, TIDAK ada timestamp setelah jam terbit!)
4. Menggunakan timestamp batas 2012-12-31 11:00 UTC & 2023-01-01 00:00 UTC (TANPA imputasi!).
5. Mencetak tabel uji 3 tanggal (2013-01-01, 2020-01-02, 2022-12-31) lengkap dengan nilai mentah,
   substitusi rumus, hasil mm/hari, dan cek assert timestamp <= jam terbit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box

ROOT_V2 = Path(__file__).resolve().parent.parent
ERA5_DIR = Path(r"D:\7. Machine Learning Hidrologi\dataset\geospasial\era5_land")
POLY_GJ = Path(r"D:\7. Machine Learning Hidrologi\dataset\geospasial\das_citarum_nanjung_srtm30m.geojson")


def _hitung_bobot_era5_das(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Hitung bobot luas irisan tiap sel grid ERA5-Land terhadap poligon DAS SRTM 30m (EPSG:32748)."""
    gdf = gpd.read_file(POLY_GJ).to_crs(epsg=32748)
    das_utm = gdf.geometry.iloc[0]
    dlat = float(abs(np.median(np.diff(lats)))) if len(lats) > 1 else 0.1
    dlon = float(abs(np.median(np.diff(lons)))) if len(lons) > 1 else 0.1

    w = np.zeros((len(lats), len(lons)), dtype=float)
    for i, la in enumerate(lats):
        for j, lo in enumerate(lons):
            cell_wgs = box(lo - dlon / 2, la - dlat / 2, lo + dlon / 2, la + dlat / 2)
            cell_utm = gpd.GeoSeries([cell_wgs], crs="EPSG:4326").to_crs(epsg=32748).iloc[0]
            w[i, j] = das_utm.intersection(cell_utm).area
    tot = float(np.sum(w))
    if tot <= 0:
        raise RuntimeError("Irisan grid ERA5-Land dengan poligon DAS bernilai 0!")
    w /= tot
    print(f"[BOBOT ERA5-DAS] Grid {len(lats)}x{len(lons)} | sel aktif={int((w > 0).sum())}/{w.size} | cakupan={100*tot/das_utm.area:.2f}%", flush=True)
    return w


def main() -> None:
    nc_files = sorted(ERA5_DIR.glob("era5_land_citarum_20??_Q?.nc"))
    batas_files = [
        ERA5_DIR / "era5_land_citarum_batas_2012_12_31.nc",
        ERA5_DIR / "era5_land_citarum_batas_2023_01_01.nc",
    ]
    for bf in batas_files:
        if not bf.exists():
            raise FileNotFoundError(f"Timestamp batas belum terunduh: {bf}")

    all_ncs = batas_files + nc_files
    print(f"Membaca {len(all_ncs)} berkas NetCDF ERA5-Land...", flush=True)

    # Hitung bobot poligon DAS dari koordinat grid berkas pertama
    ds0 = xr.open_dataset(nc_files[0])
    lats = ds0["latitude"].values
    lons = ds0["longitude"].values
    ds0.close()
    W = _hitung_bobot_era5_das(lats, lons)

    recs = []
    vars_use = ["pev", "e", "swvl1", "swvl2", "swvl3"]
    for fp in all_ncs:
        ds = xr.open_dataset(fp)
        t_col = "valid_time" if "valid_time" in ds.coords else "time"
        times = pd.to_datetime(ds[t_col].values)
        for ti, ts in enumerate(times):
            row: Dict[str, object] = {"time_utc": ts}
            for v in vars_use:
                arr = ds[v].isel({t_col: ti}).values.astype(float)
                valid = np.isfinite(arr)
                w_eff = np.where(valid, W, 0.0)
                row[v] = float(np.sum(np.where(valid, arr, 0.0) * w_eff) / np.sum(w_eff))
            recs.append(row)
        ds.close()

    df_ts = pd.DataFrame(recs).drop_duplicates("time_utc").sort_values("time_utc").set_index("time_utc")
    print(f"Total timestamp unik: {len(df_ts)} ({df_ts.index.min()} s.d. {df_ts.index.max()})", flush=True)

    dates = pd.date_range("2013-01-01", "2022-12-31", freq="D")
    rows_A, rows_B = [], []
    for d in dates:
        t_prev_11 = d - pd.Timedelta(days=1) + pd.Timedelta(hours=11)
        t_00 = d
        t_11 = d + pd.Timedelta(hours=11)
        t_next_00 = d + pd.Timedelta(days=1)

        # Pastikan TIDAK ada timestamp setelah jam terbit masing-masing skenario!
        terbit_A_utc = d + pd.Timedelta(hours=11)   # 18:00 WIB hari t == 11:00 UTC hari t
        terbit_B_utc = d + pd.Timedelta(days=1)     # 07:00 WIB hari t+1 == 00:00 UTC hari t+1
        assert max(t_prev_11, t_00, t_11) <= terbit_A_utc, f"KEBOCORAN JAM TERBIT A pada {d}"
        assert t_next_00 <= terbit_B_utc, f"KEBOCORAN JAM TERBIT B pada {d}"

        # Skenario A: akumulasi 24h [t-1 11:00 UTC .. t 11:00 UTC] = (val(t 00:00) - val(t-1 11:00)) + val(t 11:00)
        pet_A = -1000.0 * ((df_ts.loc[t_00, "pev"] - df_ts.loc[t_prev_11, "pev"]) + df_ts.loc[t_11, "pev"])
        et_A = -1000.0 * ((df_ts.loc[t_00, "e"] - df_ts.loc[t_prev_11, "e"]) + df_ts.loc[t_11, "e"])
        rows_A.append({
            "tanggal": d,
            "era5_pet": pet_A, "era5_et": et_A,
            "era5_swvl1": df_ts.loc[t_11, "swvl1"],
            "era5_swvl2": df_ts.loc[t_11, "swvl2"],
            "era5_swvl3": df_ts.loc[t_11, "swvl3"],
            "max_ts_utc": t_11,
        })

        # Skenario B: akumulasi 24h [t 00:00 UTC .. t+1 00:00 UTC] = val(t+1 00:00 UTC)
        pet_B = -1000.0 * df_ts.loc[t_next_00, "pev"]
        et_B = -1000.0 * df_ts.loc[t_next_00, "e"]
        rows_B.append({
            "tanggal": d,
            "era5_pet": pet_B, "era5_et": et_B,
            "era5_swvl1": df_ts.loc[t_next_00, "swvl1"],
            "era5_swvl2": df_ts.loc[t_next_00, "swvl2"],
            "era5_swvl3": df_ts.loc[t_next_00, "swvl3"],
            "max_ts_utc": t_next_00,
        })

    df_A = pd.DataFrame(rows_A)
    df_B = pd.DataFrame(rows_B)
    assert df_A.isna().sum().sum() == 0 and df_B.isna().sum().sum() == 0, "Ada NaN pada agregat ERA5-Land!"

    out_A = ERA5_DIR / "era5_land_das_skenario_A_2013_2022.csv"
    out_B = ERA5_DIR / "era5_land_das_skenario_B_2013_2022.csv"
    df_A.to_csv(out_A, index=False)
    df_B.to_csv(out_B, index=False)

    # Uji 3 tanggal (awal, tengah, akhir): nilai mentah, rumus, hasil mm/hari, & cek jam terbit
    uji_tgl = ["2013-01-01", "2020-01-02", "2022-12-31"]
    uji_out = {}
    print("\n=== UJI 3 TANGGAL ERA5-LAND (NILAI MENTAH, RUMUS, HASIL mm/hari, CEK JAM TERBIT) ===")
    for s_tgl in uji_tgl:
        d = pd.Timestamp(s_tgl)
        t_p11 = d - pd.Timedelta(days=1) + pd.Timedelta(hours=11)
        t_00 = d
        t_11 = d + pd.Timedelta(hours=11)
        t_n00 = d + pd.Timedelta(days=1)
        rA = df_A[df_A["tanggal"] == d].iloc[0]
        rB = df_B[df_B["tanggal"] == d].iloc[0]
        rec = {
            "mentah_m": {
                f"{t_p11} UTC (t-1 18WIB)": {"pev": round(float(df_ts.loc[t_p11, "pev"]), 6), "e": round(float(df_ts.loc[t_p11, "e"]), 6)},
                f"{t_00} UTC (t 07WIB)": {"pev": round(float(df_ts.loc[t_00, "pev"]), 6), "e": round(float(df_ts.loc[t_00, "e"]), 6)},
                f"{t_11} UTC (t 18WIB)": {"pev": round(float(df_ts.loc[t_11, "pev"]), 6), "e": round(float(df_ts.loc[t_11, "e"]), 6), "swvl1": round(float(df_ts.loc[t_11, "swvl1"]), 4)},
                f"{t_n00} UTC (t+1 07WIB)": {"pev": round(float(df_ts.loc[t_n00, "pev"]), 6), "e": round(float(df_ts.loc[t_n00, "e"]), 6), "swvl1": round(float(df_ts.loc[t_n00, "swvl1"]), 4)},
            },
            "Skenario_A_terbit_t_11UTC": {
                "rumus_PET": f"-1000 * (({df_ts.loc[t_00,'pev']:.6f} - {df_ts.loc[t_p11,'pev']:.6f}) + {df_ts.loc[t_11,'pev']:.6f})",
                "PET_mm_hari": round(float(rA["era5_pet"]), 3),
                "ET_mm_hari": round(float(rA["era5_et"]), 3),
                "swvl1": round(float(rA["era5_swvl1"]), 4),
                "max_ts_utc": str(rA["max_ts_utc"]),
            },
            "Skenario_B_terbit_t1_00UTC": {
                "rumus_PET": f"-1000 * ({df_ts.loc[t_n00,'pev']:.6f})",
                "PET_mm_hari": round(float(rB["era5_pet"]), 3),
                "ET_mm_hari": round(float(rB["era5_et"]), 3),
                "swvl1": round(float(rB["era5_swvl1"]), 4),
                "max_ts_utc": str(rB["max_ts_utc"]),
            },
        }
        uji_out[s_tgl] = rec
        print(f"\n  Tanggal {s_tgl}:")
        print(f"    Skenario A (terbit {t_11} UTC): PET={rec['Skenario_A_terbit_t_11UTC']['PET_mm_hari']} mm/h ({rec['Skenario_A_terbit_t_11UTC']['rumus_PET']}) | ET={rec['Skenario_A_terbit_t_11UTC']['ET_mm_hari']} mm/h | swvl1={rec['Skenario_A_terbit_t_11UTC']['swvl1']}")
        print(f"    Skenario B (terbit {t_n00} UTC): PET={rec['Skenario_B_terbit_t1_00UTC']['PET_mm_hari']} mm/h ({rec['Skenario_B_terbit_t1_00UTC']['rumus_PET']}) | ET={rec['Skenario_B_terbit_t1_00UTC']['ET_mm_hari']} mm/h | swvl1={rec['Skenario_B_terbit_t1_00UTC']['swvl1']}")

    sha_A = hashlib.sha256(out_A.read_bytes()).hexdigest()[:16]
    sha_B = hashlib.sha256(out_B.read_bytes()).hexdigest()[:16]
    audit_path = ROOT_V2 / "results" / "audit_era5_das_v2.json"
    audit_path.write_text(json.dumps({
        "n_hari": len(df_A), "nan_A": 0, "nan_B": 0,
        "sha256_A": sha_A, "sha256_B": sha_B,
        "ringkasan_A_mean": {c: round(float(df_A[c].mean()), 3) for c in ["era5_pet", "era5_et", "era5_swvl1", "era5_swvl2", "era5_swvl3"]},
        "ringkasan_B_mean": {c: round(float(df_B[c].mean()), 3) for c in ["era5_pet", "era5_et", "era5_swvl1", "era5_swvl2", "era5_swvl3"]},
        "uji_3_tanggal": uji_out,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SELESAI] Disimpan ke {out_A.name} (sha={sha_A}) & {out_B.name} (sha={sha_B})")


if __name__ == "__main__":
    main()
