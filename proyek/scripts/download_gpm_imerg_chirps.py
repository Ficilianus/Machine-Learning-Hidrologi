"""
Skrip Unduh Data Hujan Satelit IMERG / CHIRPS untuk Perpanjangan Seri (E101)
===========================================================================
CATATAN PENTING:
- Skrip ini HANYA disiapkan sebagai templat (TIDAK dijalankan otomatis).
- Cakupan tahun target yang memiliki data debit di Jalur B:
    * 2001-01-01 s.d. 2003-12-31
    * 2005-01-01 s.d. 2012-12-31
  (Tahun 1989 dan 2004 tidak memiliki data debit BWS, sehingga tidak perlu diunduh).

PETUNJUK AKUN & PRASYARAT:
1. Untuk NASA GPM IMERG Final Run Daily (V07B, ~0.1 deg):
   - Buat akun gratis di NASA Earthdata Login: https://urs.earthdata.nasa.gov/
   - Setujui aplikasi "NASA GESDISC DATA ARCHIVE" di profil Earthdata Anda.
   - Pasang pustaka: pip install earthaccess xarray netCDF4
   - Simpan kredensial di file .netrc atau variabel lingkungan EARTHDATA_USERNAME & EARTHDATA_PASSWORD.
2. Untuk CHIRPS v2.0 Daily (~0.05 deg, tanpa akun):
   - Dapat diunduh langsung melalui HTTPS dari UCSB Climate Hazards Center:
     https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_daily/netcdf/p05/
   - Pasang pustaka: pip install requests xarray netCDF4

KOORDINAT DAS CITARUM HULU (NANJUNG):
- Pos Duga Air Nanjung: ~6.95 LS (-6.95), ~107.53 BT (107.53)
- Bounding box DAS Citarum Hulu (perkiraan):
  lat_min = -7.30, lat_max = -6.75, lon_min = 107.35, lon_max = 107.95
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

# Periode target sesuai ketersediaan debit (1989 & 2004 kosong debit)
PERIODE_TARGET: List[Tuple[str, str]] = [
    ("2001-01-01", "2003-12-31"),
    ("2005-01-01", "2012-12-31"),
]

BBOX_CITARUM_HULU = {
    "lat_min": -7.30,
    "lat_max": -6.75,
    "lon_min": 107.35,
    "lon_max": 107.95,
}


def unduh_chirps_tahunan(folder_out: Path) -> None:
    """Mengunduh file NetCDF harian CHIRPS v2.0 per tahun lalu mengekstrak rata-rata & maks DAS."""
    import requests
    import xarray as xr
    import pandas as pd

    folder_out.mkdir(parents=True, exist_ok=True)
    tahun_list = [2001, 2002, 2003, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012]
    semua_df = []

    for yr in tahun_list:
        url = f"https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_daily/netcdf/p05/chirps-v2.0.{yr}.days_p05.nc"
        nc_path = folder_out / f"chirps_{yr}.nc"
        if not nc_path.exists():
            print(f"Mengunduh {url} ...")
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with nc_path.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        f.write(chunk)

        ds = xr.open_dataset(nc_path)
        sub = ds["precip"].sel(
            latitude=slice(BBOX_CITARUM_HULU["lat_min"], BBOX_CITARUM_HULU["lat_max"]),
            longitude=slice(BBOX_CITARUM_HULU["lon_min"], BBOX_CITARUM_HULU["lon_max"]),
        )
        df_yr = pd.DataFrame({
            "tanggal": pd.to_datetime(sub["time"].values),
            "hujan_mean_mm": sub.mean(dim=("latitude", "longitude")).values,
            "hujan_max_cell_mm": sub.max(dim=("latitude", "longitude")).values,
        })
        semua_df.append(df_yr)
        ds.close()

    df_all = pd.concat(semua_df, ignore_index=True).sort_values("tanggal")
    out_csv = folder_out / "chirps_citarum_hulu_2001_2012.csv"
    df_all.to_csv(out_csv, index=False)
    print(f"Selesai! Disimpan ke {out_csv} ({len(df_all)} baris).")


def unduh_imerg_earthdata(folder_out: Path) -> None:
    """Mengunduh GPM IMERG Final Daily V07B menggunakan earthaccess (memerlukan akun NASA Earthdata)."""
    import earthaccess

    folder_out.mkdir(parents=True, exist_ok=True)
    earthaccess.login(strategy="interactive")
    for t_awal, t_akhir in PERIODE_TARGET:
        results = earthaccess.search_data(
            short_name="GPM_3IMERGDF",
            version="07",
            temporal=(t_awal, t_akhir),
            bounding_box=(
                BBOX_CITARUM_HULU["lon_min"],
                BBOX_CITARUM_HULU["lat_min"],
                BBOX_CITARUM_HULU["lon_max"],
                BBOX_CITARUM_HULU["lat_max"],
            ),
        )
        print(f"Periode {t_awal} s.d. {t_akhir}: ditemukan {len(results)} granule IMERG.")
        earthaccess.download(results, str(folder_out / f"imerg_{t_awal[:4]}_{t_akhir[:4]}"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Unduh data hujan CHIRPS/IMERG untuk E101.")
    parser.add_argument("--sumber", choices=["chirps", "imerg"], default="chirps")
    parser.add_argument(
        "--out",
        default=r"D:\7. Machine Learning Hidrologi\dataset\dataset debit n curah hujan\satelit_tambahan",
        help="Folder tujuan penyimpanan",
    )
    args = parser.parse_args()
    out_dir = Path(args.out)

    if args.sumber == "chirps":
        unduh_chirps_tahunan(out_dir)
    else:
        unduh_imerg_earthdata(out_dir)


if __name__ == "__main__":
    main()
