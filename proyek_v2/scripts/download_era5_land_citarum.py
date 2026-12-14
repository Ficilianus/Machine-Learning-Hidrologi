"""
Skrip Unduh & Agregasi ERA5-Land (Copernicus CDS) untuk DAS Citarum Hulu (2013-2022)
====================================================================================
- Dipecah per kuartal (Q1..Q4) dengan 2 jam kunci (`00:00 UTC` = 07:00 WIB & `11:00 UTC` = 18:00 WIB)
  agar selalu jauh di bawah batas `cost limits` CDS (~1.100 field/permintaan) dan resumable per kuartal.
- Subset sisi server CDS: `area = [-6.60, 107.20, -7.40, 108.10]` (kotak 8x9 DAS Citarum Hulu).
- Variabel: `potential_evaporation`, `total_evaporation`, `volumetric_soil_water_layer_1..3`, `2m_temperature`.
- Token dibaca otomatis dari `%USERPROFILE%\\.cdsapirc` (tidak pernah disimpan/dicetak di kode/log).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

AREA_NWSE = [-6.60, 107.20, -7.40, 108.10]
VARS_ERA5 = [
    "potential_evaporation",
    "total_evaporation",
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3",
    "2m_temperature",
]
KUARTAL = [
    ("Q1", ["01", "02", "03"]),
    ("Q2", ["04", "05", "06"]),
    ("Q3", ["07", "08", "09"]),
    ("Q4", ["10", "11", "12"]),
]


def _cek_cdsapirc() -> None:
    if not (Path.home() / ".cdsapirc").exists():
        raise RuntimeError("Berkas %USERPROFILE%\\.cdsapirc belum ditemukan.")


def unduh_tahun_era5(tahun: int, out_dir: Path, bulan_list: list[int] | None = None) -> Path:
    import cdsapi
    import xarray as xr

    _cek_cdsapirc()
    out_dir.mkdir(parents=True, exist_ok=True)
    c = cdsapi.Client(url="https://cds.climate.copernicus.eu/api")

    chunks = [("M" + f"{bulan_list[0]:02d}", [f"{m:02d}" for m in bulan_list])] if bulan_list else KUARTAL
    dfs_q = []

    for q_tag, months in chunks:
        nc_path = out_dir / f"era5_land_citarum_{tahun}_{q_tag}.nc"
        if not nc_path.exists():
            print(f"[CDS] Mengunduh ERA5-Land {tahun} {q_tag} (bulan={months}, area={AREA_NWSE})...", flush=True)
            c.retrieve(
                "reanalysis-era5-land",
                {
                    "variable": VARS_ERA5,
                    "year": str(tahun),
                    "month": months,
                    "day": [f"{d:02d}" for d in range(1, 32)],
                    "time": ["00:00", "11:00"],
                    "data_format": "netcdf",
                    "download_format": "unarchived",
                    "area": AREA_NWSE,
                },
                str(nc_path),
            )
            print(f"[CDS] Selesai: {nc_path.name} ({nc_path.stat().st_size/1e6:.2f} MB)", flush=True)
        else:
            print(f"[RESUME SKIP] Sudah ada {nc_path.name}", flush=True)

        ds = xr.open_dataset(nc_path)
        t_col = "valid_time" if "valid_time" in ds.coords else "time"
        spatial_dims = [d for d in ds.dims if d != t_col]
        df_q = ds.mean(dim=spatial_dims).to_dataframe().reset_index()
        ds.close()
        df_q["tanggal"] = pd.to_datetime(df_q[t_col]).dt.floor("D")
        dfs_q.append(df_q.groupby("tanggal").mean(numeric_only=True).reset_index())

    df_yr = pd.concat(dfs_q, ignore_index=True).groupby("tanggal").mean(numeric_only=True).reset_index().sort_values("tanggal")
    tag_csv = f"{tahun}_{bulan_list[0]:02d}" if (bulan_list and len(bulan_list) == 1) else str(tahun)
    csv_path = out_dir / f"era5_land_citarum_harian_{tag_csv}.csv"
    df_yr.to_csv(csv_path, index=False)
    print(f"[ERA5] Tahun {tag_csv} selesai -> {csv_path.name} ({len(df_yr)} hari).", flush=True)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Unduh subset ERA5-Land DAS Citarum Hulu per kuartal (resumable).")
    parser.add_argument("--tahun", type=int, nargs="+", default=[2020])
    parser.add_argument("--bulan", type=int, nargs="+", default=None)
    parser.add_argument("--out", default=r"D:\7. Machine Learning Hidrologi\dataset\geospasial\era5_land")
    args = parser.parse_args()
    for yr in args.tahun:
        unduh_tahun_era5(yr, Path(args.out), args.bulan)


if __name__ == "__main__":
    main()
