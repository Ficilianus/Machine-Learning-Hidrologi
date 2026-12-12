"""
Skrip Unduh Subset Sisi Server (GES DISC OPeNDAP) GPM IMERG V07B Half-Hourly — Resumable (SEMUA SEL)
====================================================================================================
Perubahan penting:
1. MENYIMPAN SEMUA SEL GRID MENTAH (42 sel = 6 lat x 7 lon) PER 30 MENIT:
   - Checkpoint resumable menyimpan seluruh 42 kolom `c_r{r}_c{c}` (mm per 30 menit) per granule.
   - Setelah unduhan selesai, seluruh grid 30-menitan disimpan ke:
     (a) `imerg_30m_cells_<produk>_<tag>.nc` (NetCDF4 terkompresi via `h5netcdf`, dimensi `(time, lat, lon)`), DAN
     (b) `imerg_30m_cells_<produk>_<tag>.parquet` (jika `pyarrow` terpasang).
   - Dengan demikian, pembobotan ulang memakai poligon DAS atau pembagian hulu/tengah/hilir
     dapat dilakukan kapan saja secara lokal TANPA perlu mengunduh ulang dari NASA.
2. PEMBOBOTAN POLIGON DAS (LUAS IRISAN):
   - Jika diberikan `--bobot-csv <bobot_sel_das.csv>` (dihasilkan oleh `proses_poligon_das.py`
     dari poligon DAS Citarum Hulu ~1.718 km2), agregasi harian Skenario A & B dihitung sebagai
     rata-rata berbobot luas irisan sel dengan poligon DAS (beserta sub-zona hulu/tengah/hilir
     berdasarkan poligon, BUKAN kotak persegi).
3. CEK KETAT BATAS HARI:
   - Skenario A (`18:00 WIB t-1 s.d. 18:00 WIB t`, terbit `18:00 WIB hari t`)
   - Skenario B (`07:00 WIB t s.d. 07:00 WIB t+1`, terbit `07:00 WIB hari t+1`; assert identik `00:00 UTC`)
4. KEAMANAN KREDENSIAL:
   - Hanya membaca `%USERPROFILE%\\_netrc` atau `EARTHDATA_TOKEN` (tidak pernah meminta/menyimpan password).
"""

from __future__ import annotations

import argparse
import calendar
import io
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Bounding box diperlebar 1 sel di tiap sisi: 8 lat x 9 lon = 72 sel
# Grid IMERG 0.1 deg:
#   lon: -179.95 .. +179.95 (3600 sel) -> pusat 107.25..108.05 (tepi 107.20..108.10 BT) => indeks 2872..2880 (9 sel)
#   lat:  -89.95 ..  +89.95 (1800 sel) -> pusat  -7.35.. -6.65 (tepi  -7.40.. -6.60 LS) => indeks  826.. 833 (8 sel)
LON_I0 = int(round((107.25 + 179.95) / 0.1))  # 2872
LON_I1 = int(round((108.05 + 179.95) / 0.1))  # 2880 (9 sel)
LAT_I0 = int(round((-7.35 + 89.95) / 0.1))    # 826
LAT_I1 = int(round((-6.65 + 89.95) / 0.1))    # 833  (8 sel)
N_LAT = LAT_I1 - LAT_I0 + 1                   # 8
N_LON = LON_I1 - LON_I0 + 1                   # 9
N_CELLS = N_LAT * N_LON                       # 72
LAT_CENTERS = np.round(-89.95 + 0.1 * np.arange(LAT_I0, LAT_I1 + 1), 2)
LON_CENTERS = np.round(-179.95 + 0.1 * np.arange(LON_I0, LON_I1 + 1), 2)
CELL_COLS = [f"c_r{r}_c{c}" for r in range(N_LAT) for c in range(N_LON)]

DEFAULT_GPM_LAMA = Path(
    r"D:\7. Machine Learning Hidrologi\dataset\dataset debit n curah hujan\merged_MA_PUBDEB_GPM_clean.csv"
)


def _autentikasi_aman():
    import earthaccess

    has_netrc = (Path.home() / ".netrc").exists() or (Path.home() / "_netrc").exists()
    has_env = bool(os.environ.get("EARTHDATA_TOKEN")) or (
        bool(os.environ.get("EARTHDATA_USERNAME")) and bool(os.environ.get("EARTHDATA_PASSWORD"))
    )
    if not has_netrc and not has_env:
        raise RuntimeError(
            "Kredensial NASA Earthdata belum terkonfigurasi (~/_netrc atau EARTHDATA_TOKEN). "
            "Siapkan kredensial secara mandiri di luar repositori lalu jalankan ulang skrip ini."
        )
    strategy = "environment" if has_env else "netrc"
    auth = earthaccess.login(strategy=strategy)
    if not auth or not getattr(auth, "authenticated", False):
        raise RuntimeError(f"Autentikasi Earthdata via '{strategy}' gagal.")
    return earthaccess.get_requests_https_session()


def _ekstrak_url_opendap(granule) -> Optional[str]:
    related = granule.get("umm", {}).get("RelatedUrls", [])
    for link in related:
        if link.get("Type") == "USE SERVICE API" and "OPENDAP" in str(link.get("Subtype", "")).upper():
            return str(link["URL"]).rstrip("/")
    for u in granule.data_links():
        if "/data/GPM_L3/" in u:
            return u.replace("https://data.gesdisc.earthdata.nasa.gov/data/", "https://gpm1.gesdisc.eosdis.nasa.gov/opendap/")
    return None


def _parse_waktu_dari_nama(url: str) -> pd.Timestamp:
    m = re.search(r"(\d{8})-S(\d{6})", url)
    if not m:
        raise ValueError(f"Gagal mem-parsing waktu UTC dari URL: {url}")
    return pd.to_datetime(m.group(1) + m.group(2), format="%Y%m%d%H%M%S")


def _deteksi_variabel_opendap(session, sample_url: str) -> Tuple[str, str]:
    r = session.get(f"{sample_url}.dds", timeout=30)
    r.raise_for_status()
    dds = r.text
    for var_cand in ("precipitation", "precipitationCal", "Grid_precipitation"):
        m = re.search(rf"\b{var_cand}\s*\[([^\]]+)\]\s*\[([^\]]+)\]\s*\[([^\]]+)\]", dds)
        if m:
            dims = [d.split("=")[0].strip().lower() for d in m.groups()]
            order = "lon_lat" if "lon" in dims[1] else "lat_lon"
            print(f"[OPeNDAP DDS] Variabel: '{var_cand}' | dimensi={dims} ({order})")
            return var_cand, order
    raise RuntimeError(f"Variabel hujan tidak ditemukan pada DDS OPeNDAP ({sample_url}.dds).")


def _unduh_satu_granule_subset(
    session,
    opendap_url: str,
    var_name: str,
    dim_order: str,
    max_retries: int = 4,
) -> Dict[str, float | str]:
    """Unduh subset 6x7 sel via OPeNDAP `.nc4` dan kembalikan SEMUA 42 nilai sel (mm per 30 menit)."""
    import xarray as xr

    if dim_order == "lon_lat":
        ce = f"{var_name}[0:0][{LON_I0}:{LON_I1}][{LAT_I0}:{LAT_I1}],lon[{LON_I0}:{LON_I1}],lat[{LAT_I0}:{LAT_I1}]"
    else:
        ce = f"{var_name}[0:0][{LAT_I0}:{LAT_I1}][{LON_I0}:{LON_I1}],lat[{LAT_I0}:{LAT_I1}],lon[{LON_I0}:{LON_I1}]"
    req_url = f"{opendap_url}.nc4?{ce}"

    last_err = None
    for attempt in range(max_retries):
        try:
            resp = session.get(req_url, timeout=45)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (2 ** attempt))
                continue
            resp.raise_for_status()
            ds = xr.open_dataset(io.BytesIO(resp.content), engine="h5netcdf")
            arr = ds[var_name].values.astype(np.float32).squeeze()
            ds.close()
            arr = np.where((arr < 0) | (~np.isfinite(arr)), np.nan, arr) * np.float32(0.5)
            if dim_order == "lon_lat":
                arr = arr.T  # seragamkan ke (N_LAT=6, N_LON=7)

            t_utc = _parse_waktu_dari_nama(opendap_url)
            rec: Dict[str, float | str] = {
                "granule_id": Path(opendap_url).name,
                "time_utc": t_utc.strftime("%Y-%m-%d %H:%M:%S"),
                "bytes_subset": len(resp.content),
            }
            flat = arr.reshape(-1)
            for col, val in zip(CELL_COLS, flat):
                rec[col] = round(float(val), 5) if np.isfinite(val) else np.nan
            return rec
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (2 ** attempt))
    raise RuntimeError(f"Gagal unduh subset ({Path(opendap_url).name}): {last_err}")


def simpan_arsip_42sel(df_30m: pd.DataFrame, out_dir: Path, produk: str, tag_output: str) -> None:
    """Simpan seluruh 42 sel per 30 menit ke NetCDF4 (h5netcdf) & Parquet (jika pyarrow ada)."""
    import xarray as xr

    df = df_30m.copy()
    df["time_utc"] = pd.to_datetime(df["time_utc"])
    df = df.sort_values("time_utc").drop_duplicates("granule_id").reset_index(drop=True)

    # 1. Simpan NetCDF4 terkompresi (time, lat, lon) — selalu tersedia karena h5netcdf terpasang
    mat = df[CELL_COLS].to_numpy(dtype=np.float32).reshape(len(df), N_LAT, N_LON)
    ds_out = xr.Dataset(
        {"precip_mm_30m": (["time", "lat", "lon"], mat)},
        coords={"time": df["time_utc"].to_numpy(), "lat": LAT_CENTERS, "lon": LON_CENTERS},
        attrs={"units": "mm/30min", "source": f"GPM IMERG V07 {produk} OPeNDAP subset 6x7"},
    )
    nc_path = out_dir / f"imerg_30m_cells72_{produk}_{tag_output}.nc"
    ds_out.to_netcdf(nc_path, engine="h5netcdf", encoding={"precip_mm_30m": {"zlib": True, "complevel": 4}})
    print(f"[ARSIP 72 SEL] Disimpan ke NetCDF4: {nc_path.name} ({nc_path.stat().st_size/1e6:.2f} MB)")

    # 2. Simpan Parquet juga jika pyarrow tersedia
    try:
        pq_path = out_dir / f"imerg_30m_cells72_{produk}_{tag_output}.parquet"
        df[["granule_id", "time_utc"] + CELL_COLS].to_parquet(pq_path, index=False, compression="snappy")
        print(f"[ARSIP 72 SEL] Disimpan ke Parquet: {pq_path.name} ({pq_path.stat().st_size/1e6:.2f} MB)")
    except ImportError:
        print("[INFO] pyarrow belum terpasang; arsip 72 sel tetap tersimpan utuh dalam NetCDF4 (.nc) & CSV checkpoint.")


def agregasi_dari_42sel(
    df_30m: pd.DataFrame,
    t_awal_target: pd.Timestamp,
    t_akhir_target: pd.Timestamp,
    bobot_csv: Optional[Path] = None,
    gpm_lama_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Hitung agregasi harian Skenario A (18:00 WIB t-1..t) dan Skenario B (07:00 WIB t..t+1 == 00:00 UTC)
    dari matriks 42 sel. Jika `bobot_csv` disediakan, menggunakan bobot luas irisan poligon DAS
    dan sub-zona hulu/tengah/hilir berbasis poligon.
    """
    df = df_30m.copy()
    df["time_utc"] = pd.to_datetime(df["time_utc"])
    df = df.sort_values("time_utc").drop_duplicates("granule_id").reset_index(drop=True)
    vals = df[CELL_COLS].to_numpy(dtype=np.float64)  # (T, 42)

    if bobot_csv is not None and bobot_csv.exists():
        df_w = pd.read_csv(bobot_csv).set_index("cell_col").loc[CELL_COLS]
        w_das = df_w["bobot_das"].to_numpy(dtype=np.float64)
        w_hulu = df_w["bobot_hulu"].to_numpy(dtype=np.float64)
        w_tengah = df_w["bobot_tengah"].to_numpy(dtype=np.float64)
        w_hilir = df_w["bobot_hilir"].to_numpy(dtype=np.float64)
        mask_das = w_das > 0
        print(f"[BOBOT POLIGON] Menggunakan bobot luas irisan DAS dari {bobot_csv.name} ({int(mask_das.sum())}/42 sel aktif).")
    else:
        w_das = np.full(len(CELL_COLS), 1.0 / len(CELL_COLS), dtype=np.float64)
        w_hulu = np.zeros(len(CELL_COLS), dtype=np.float64)
        w_tengah = np.zeros(len(CELL_COLS), dtype=np.float64)
        w_hilir = np.zeros(len(CELL_COLS), dtype=np.float64)
        mask_das = np.ones(len(CELL_COLS), dtype=bool)
        print(f"[PERINGATAN] Bobot poligon DAS belum diberikan -> memakai rata-rata seragam {len(CELL_COLS)} sel sementara (hulu/tengah/hilir=NaN).")

    def _wmean(mat: np.ndarray, w: np.ndarray) -> np.ndarray:
        if np.sum(w) <= 0:
            return np.full(len(mat), np.nan)
        valid = np.isfinite(mat)
        num = np.where(valid, mat, 0.0) @ w
        den = valid.astype(float) @ w
        return np.where(den > 0, num / den, np.nan)

    df["mean_kotak_mm_30m"] = np.nanmean(vals, axis=1)
    df["mean_mm_30m"] = _wmean(vals, w_das)
    df["max_cell_mm_30m"] = np.nanmax(vals[:, mask_das], axis=1)
    df["frac_wet_30m"] = np.nanmean(vals[:, mask_das] > 0.1, axis=1)
    df["hulu_mm_30m"] = _wmean(vals, w_hulu)
    df["tengah_mm_30m"] = _wmean(vals, w_tengah)
    df["hilir_mm_30m"] = _wmean(vals, w_hilir)

    df["time_wib"] = df["time_utc"] + pd.Timedelta(hours=7)
    df["hari_utc00"] = df["time_utc"].dt.floor("D")
    df["hari_B_wib07"] = (df["time_wib"] - pd.Timedelta(hours=7)).dt.floor("D")
    df["hari_A_wib18"] = (df["time_wib"] + pd.Timedelta(hours=6)).dt.floor("D")

    df["roll_1h"] = df["mean_mm_30m"].rolling(2, min_periods=1).sum()
    df["roll_3h"] = df["mean_mm_30m"].rolling(6, min_periods=1).sum()
    df["roll_6h"] = df["mean_mm_30m"].rolling(12, min_periods=1).sum()

    def _agg(col_hari: str, prefix: str) -> pd.DataFrame:
        g = df.groupby(col_hari).agg(
            mm=("mean_mm_30m", "sum"),
            kotak_mm=("mean_kotak_mm_30m", "sum"),
            max_cell_mm=("max_cell_mm_30m", "sum"),
            frac_wet=("frac_wet_30m", "mean"),
            hulu_mm=("hulu_mm_30m", "sum"),
            tengah_mm=("tengah_mm_30m", "sum"),
            hilir_mm=("hilir_mm_30m", "sum"),
            max_1h_mm=("roll_1h", "max"),
            max_3h_mm=("roll_3h", "max"),
            max_6h_mm=("roll_6h", "max"),
            durasi_jam=("mean_mm_30m", lambda s: float(np.sum(s > 0.1) * 0.5)),
            n_steps_30m=("mean_mm_30m", "count"),
        ).reset_index().rename(columns={col_hari: "tanggal"})
        g = g[(g["tanggal"] >= t_awal_target) & (g["tanggal"] <= t_akhir_target)].reset_index(drop=True)
        return g.rename(columns={c: f"{prefix}_{c}" for c in g.columns if c != "tanggal"})

    df_utc00 = _agg("hari_utc00", "gpm_utc00")
    df_B = _agg("hari_B_wib07", "gpm_B")
    df_A = _agg("hari_A_wib18", "gpm_A")

    chk = pd.merge(df_utc00[["tanggal", "gpm_utc00_mm"]], df_B[["tanggal", "gpm_B_mm"]], on="tanggal", how="outer")
    max_diff = float(np.max(np.abs(chk["gpm_utc00_mm"] - chk["gpm_B_mm"])))
    if not np.isfinite(max_diff) or max_diff > 1e-6:
        raise AssertionError(f"BUG BATAS HARI: Skenario B (07:00 WIB) != 00:00 UTC (max_diff={max_diff:.6f} mm)!")
    print(f"[LULUS CEK BATAS HARI] Skenario B (07:00 WIB) == 00:00 UTC identik (max_diff={max_diff:.2e} mm).")

    df_out = pd.merge(df_A, df_B, on="tanggal", how="outer").sort_values("tanggal").reset_index(drop=True)

    if gpm_lama_csv is not None and gpm_lama_csv.exists():
        df_old = pd.read_csv(gpm_lama_csv)
        tgl_col = next((c for c in df_old.columns if c.lower() in {"date", "tanggal", "tgl"}), None)
        ch_col = next((c for c in df_old.columns if c.lower() in {"gpm_mm", "curah_hujan", "hujan_mm", "ch_mm", "precip_mm"}), None)
        if tgl_col and ch_col:
            df_old = df_old[[tgl_col, ch_col]].copy()
            df_old.columns = ["tanggal", "gpm_lama_mm"]
            df_old["tanggal"] = pd.to_datetime(df_old["tanggal"])
            m = pd.merge(df_out[["tanggal", "gpm_B_mm", "gpm_B_kotak_mm", "gpm_A_mm"]], df_old, on="tanggal", how="inner").dropna()
            if not m.empty:
                print(f"\n=== VALIDASI vs GPM HARIAN LAMA (kolom='{ch_col}', n={len(m)} hari) ===")
                for col, lbl in [
                    ("gpm_B_mm", "Skenario B Berbobot DAS (07 WIB)"),
                    ("gpm_B_kotak_mm", "Skenario B Rata-rata Kotak 72sel"),
                    ("gpm_A_mm", "Skenario A Berbobot DAS (18 WIB)"),
                ]:
                    diff = m[col] - m["gpm_lama_mm"]
                    print(
                        f"  {lbl:<33}: total={m[col].sum():.2f} mm (lama={m['gpm_lama_mm'].sum():.2f}, "
                        f"rasio={m[col].sum()/max(m['gpm_lama_mm'].sum(),1e-6):.4f}) | "
                        f"Bias={np.mean(diff):+.2f} | MAE={np.mean(np.abs(diff)):.2f} | r0={m[col].corr(m['gpm_lama_mm']):.4f}"
                    )
                d_dk = m["gpm_B_mm"] - m["gpm_B_kotak_mm"]
                print(
                    f"  {'DAS vs Kotak 72sel (Skenario B)':<33}: "
                    f"Bias={np.mean(d_dk):+.2f} | MAE={np.mean(np.abs(d_dk)):.2f} | r0={m['gpm_B_mm'].corr(m['gpm_B_kotak_mm']):.4f}"
                )
    return df_out


def unduh_rentang_opendap(
    t_awal_target: pd.Timestamp,
    t_akhir_target: pd.Timestamp,
    tag_output: str,
    out_dir: Path,
    produk: str = "final",
    workers: int = 6,
    bobot_csv: Optional[Path] = None,
    gpm_lama_csv: Optional[Path] = DEFAULT_GPM_LAMA,
) -> Path:
    import earthaccess

    session = _autentikasi_aman()
    short_name = "GPM_3IMERGHH" if produk == "final" else "GPM_3IMERGHHL"

    t_q_awal = (t_awal_target - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    t_q_akhir = (t_akhir_target + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    print(f"Mencari granule {short_name} v07 untuk {t_q_awal} s.d. {t_q_akhir}...")
    granules = earthaccess.search_data(short_name=short_name, version="07", temporal=(t_q_awal, t_q_akhir))
    urls = [u for g in granules if (u := _ekstrak_url_opendap(g)) is not None]
    if not urls:
        raise RuntimeError("Tidak ada URL OPeNDAP ditemukan.")

    # Checkpoint baru menyimpan SEMUA 72 sel (8x9)
    ckpt_path = out_dir / f"checkpoint_cells72_30m_{produk}_{tag_output}.csv"
    done_ids = set()
    if ckpt_path.exists():
        df_ex = pd.read_csv(ckpt_path, usecols=["granule_id"])
        done_ids = set(df_ex["granule_id"].astype(str))
        print(f"[RESUME] {len(done_ids)} granule (72 sel) sudah ada di {ckpt_path.name}.")

    todo_urls = [u for u in urls if Path(u).name not in done_ids]
    print(f"Total={len(urls)} | Sisa={len(todo_urls)} granule (menyimpan SEMUA 72 sel 8x9 per 30 menit).")

    if todo_urls:
        var_name, dim_order = _deteksi_variabel_opendap(session, todo_urls[0])
        t0 = time.time()
        batch_rows: List[Dict] = []
        total_bytes = 0
        gagal = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_unduh_satu_granule_subset, session, u, var_name, dim_order): u for u in todo_urls}
            for i, fut in enumerate(as_completed(futs), start=1):
                try:
                    rec = fut.result()
                    batch_rows.append(rec)
                    total_bytes += int(rec["bytes_subset"])
                except Exception as exc:
                    gagal += 1
                    print(f"[GAGAL] {exc}")
                if len(batch_rows) >= 100 or i == len(todo_urls):
                    pd.DataFrame(batch_rows).to_csv(ckpt_path, mode="a", header=not ckpt_path.exists(), index=False)
                    batch_rows.clear()
                    elapsed = time.time() - t0
                    rate = i / max(elapsed, 1e-3)
                    eta_min = (len(todo_urls) - i) / max(rate, 1e-3) / 60.0
                    print(f"  Progres: {i}/{len(todo_urls)} ({100*i/len(todo_urls):.1f}%) | {total_bytes/1e6:.2f} MB | {rate:.1f} gran/s | ETA ~{eta_min:.1f} mnt | gagal={gagal}")
        if gagal > 0:
            raise RuntimeError(f"{gagal} granule gagal. Jalankan ulang perintah yang sama untuk resume.")

    df_30m = pd.read_csv(ckpt_path)
    simpan_arsip_42sel(df_30m, out_dir, produk, tag_output)
    df_out = agregasi_dari_42sel(df_30m, t_awal_target, t_akhir_target, bobot_csv=bobot_csv, gpm_lama_csv=gpm_lama_csv)
    out_csv = out_dir / f"imerg_v07_{produk}_AB_{tag_output}.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"Selesai! Disimpan ke {out_csv} ({len(df_out)} hari).")
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Unduh subset OPeNDAP GPM IMERG V07B (menyimpan SEMUA 42 sel per 30 menit).")
    parser.add_argument("--bulan", type=str, default=None, help="Mode uji 1 bulan, format YYYY-MM")
    parser.add_argument("--tahun", type=int, nargs="+", default=None, help="Daftar tahun penuh")
    parser.add_argument("--produk", choices=["final", "late"], default="final")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--bobot-csv", type=str, default=None, help="CSV bobot luas irisan poligon DAS (dari proses_poligon_das.py)")
    parser.add_argument("--gpm-lama", type=str, default=str(DEFAULT_GPM_LAMA))
    parser.add_argument("--out", default=r"D:\7. Machine Learning Hidrologi\dataset\dataset debit n curah hujan\imerg_v07_halfhourly")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bobot_csv = Path(args.bobot_csv) if args.bobot_csv else None
    gpm_lama = Path(args.gpm_lama) if args.gpm_lama else None

    if args.bulan:
        yr, mo = map(int, args.bulan.split("-"))
        last_day = calendar.monthrange(yr, mo)[1]
        unduh_rentang_opendap(
            pd.Timestamp(f"{yr:04d}-{mo:02d}-01"), pd.Timestamp(f"{yr:04d}-{mo:02d}-{last_day:02d}"),
            tag_output=f"{yr:04d}_{mo:02d}", out_dir=out_dir, produk=args.produk, workers=args.workers,
            bobot_csv=bobot_csv, gpm_lama_csv=gpm_lama,
        )
    elif args.tahun:
        for yr in args.tahun:
            unduh_rentang_opendap(
                pd.Timestamp(f"{yr:04d}-01-01"), pd.Timestamp(f"{yr:04d}-12-31"),
                tag_output=str(yr), out_dir=out_dir, produk=args.produk, workers=args.workers,
                bobot_csv=bobot_csv, gpm_lama_csv=gpm_lama,
            )
    else:
        parser.error("Berikan --bulan YYYY-MM atau --tahun YYYY ...")


if __name__ == "__main__":
    main()
