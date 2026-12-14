"""
Unduh 2 timestamp batas ERA5-Land yang kurang agar tidak ada imputasi:
- 2012-12-31 11:00 UTC (untuk akumulasi 24 jam Skenario A pada 2013-01-01)
- 2023-01-01 00:00 UTC (untuk akumulasi 24 jam & nilai sesaat Skenario B pada 2022-12-31)
"""

from __future__ import annotations

from pathlib import Path
import cdsapi

OUT_DIR = Path(r"D:\7. Machine Learning Hidrologi\dataset\geospasial\era5_land")
AREA_NWSE = [-6.60, 107.20, -7.40, 108.10]
VARS_ERA5 = [
    "potential_evaporation",
    "total_evaporation",
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3",
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    c = cdsapi.Client(url="https://cds.climate.copernicus.eu/api")
    jobs = [
        ("era5_land_citarum_batas_2012_12_31.nc", "2012", "12", "31", ["00:00", "11:00"]),
        ("era5_land_citarum_batas_2023_01_01.nc", "2023", "01", "01", ["00:00", "11:00"]),
    ]
    for fname, yr, mo, dy, times in jobs:
        out_nc = OUT_DIR / fname
        if out_nc.exists():
            print(f"[SKIP] Sudah ada {fname}", flush=True)
            continue
        print(f"[CDS] Mengunduh batas {yr}-{mo}-{dy} {times}...", flush=True)
        c.retrieve(
            "reanalysis-era5-land",
            {
                "variable": VARS_ERA5,
                "year": yr,
                "month": mo,
                "day": dy,
                "time": times,
                "data_format": "netcdf",
                "download_format": "unarchived",
                "area": AREA_NWSE,
            },
            str(out_nc),
        )
        print(f"[CDS] Selesai: {fname} ({out_nc.stat().st_size/1e3:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
