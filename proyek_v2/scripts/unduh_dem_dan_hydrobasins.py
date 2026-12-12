"""
Unduh DEM SRTM 30m (NASA SRTMGL1 v003 via earthaccess) & HydroBASINS Level 12 (HydroSHEDS)
untuk delineasi DAS Citarum Hulu di atas PDA Nanjung.
Hanya menggunakan netrc/env (tidak pernah meminta/menyimpan password di kode/log).
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import requests

OUT_ROOT = Path(r"D:\7. Machine Learning Hidrologi\dataset\geospasial")
SRTM_DIR = OUT_ROOT / "srtm_30m"
HYBAS_DIR = OUT_ROOT / "hydrobasins"

# Bounding box mencakup seluruh kotak 8x9 IMERG (-7.40..-6.60, 107.20..108.10)
BBOX_SRTM = (107.15, -7.45, 108.15, -6.55)  # (lon_min, lat_min, lon_max, lat_max)


def unduh_srtm_30m() -> list[Path]:
    import earthaccess

    SRTM_DIR.mkdir(parents=True, exist_ok=True)
    existing_hgt = sorted(SRTM_DIR.glob("*.hgt"))
    if len(existing_hgt) >= 4:
        print(f"[SKIP SRTM] Sudah ada {len(existing_hgt)} tile .hgt di {SRTM_DIR}")
        return existing_hgt

    has_netrc = (Path.home() / ".netrc").exists() or (Path.home() / "_netrc").exists()
    has_env = bool(os.environ.get("EARTHDATA_TOKEN"))
    strategy = "environment" if has_env else "netrc"
    auth = earthaccess.login(strategy=strategy)
    if not auth or not getattr(auth, "authenticated", False):
        raise RuntimeError("Autentikasi NASA Earthdata gagal.")

    print(f"Mencari tile SRTMGL1 v003 untuk bbox {BBOX_SRTM}...")
    granules = earthaccess.search_data(
        short_name="SRTMGL1",
        version="003",
        bounding_box=BBOX_SRTM,
    )
    print(f"Ditemukan {len(granules)} tile SRTM 30m. Mengunduh...")
    files = earthaccess.download(granules, str(SRTM_DIR))
    for fp in files:
        p = Path(fp)
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p, "r") as zf:
                zf.extractall(SRTM_DIR)
    hgts = sorted(SRTM_DIR.glob("*.hgt"))
    print(f"SRTM 30m siap: {[h.name for h in hgts]}")
    return hgts


def unduh_hydrobasins_l12() -> Path:
    HYBAS_DIR.mkdir(parents=True, exist_ok=True)
    # Cek Australia/Indonesia ('au') dulu (lebih kecil ~30 MB, mencakup Jawa); fallback ke 'as' jika perlu
    for reg in ("au", "as"):
        shp_exist = list(HYBAS_DIR.glob(f"hybas_{reg}_lev12_v1c*.shp"))
        if shp_exist:
            print(f"[SKIP HydroBASINS] Sudah ada {shp_exist[0].name}")
            return shp_exist[0]

    url = "https://data.hydrosheds.org/file/hydrobasins/standard/hybas_au_lev12_v1c.zip"
    zip_path = HYBAS_DIR / "hybas_au_lev12_v1c.zip"
    print(f"Mengunduh HydroBASINS Level 12 (region 'au') dari {url}...")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"Unduhan selesai ({zip_path.stat().st_size/1e6:.1f} MB). Mengekstrak...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(HYBAS_DIR)
    shps = list(HYBAS_DIR.glob("hybas_au_lev12_v1c*.shp"))
    print(f"HydroBASINS Level 12 siap: {[s.name for s in shps]}")
    return shps[0]


if __name__ == "__main__":
    unduh_srtm_30m()
    unduh_hydrobasins_l12()
