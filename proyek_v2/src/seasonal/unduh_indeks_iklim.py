"""
unduh_indeks_iklim.py
=====================
Mengunduh indeks iklim publik resmi NOAA PSL/CPC (tanpa kredensial):
  1. Nino3.4 (anomali bulanan ERSSTv5, NOAA PSL)
  2. ONI (Oceanic Nino Index 3-bulanan, NOAA PSL)
  3. DMI / IOD (Dipole Mode Index HadISST, NOAA PSL)
  4. SOI (Southern Oscillation Index, NOAA PSL)
  5. MJO OMI (Outgoing Longwave Radiation MJO Index harian -> agregasi bulanan, NOAA PSL)

Menyimpan file mentah + CSV bulanan terverifikasi ke:
  D:/7. Machine Learning Hidrologi/dataset/dataset debit n curah hujan/iklim_publik/
dan mencetak verifikasi El Nino 2015 serta La Nina 2020-2021.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
import urllib.request

import numpy as np
import pandas as pd

OUT_DIR = Path(r"D:\7. Machine Learning Hidrologi\dataset\dataset debit n curah hujan\iklim_publik")
OUT_DIR.mkdir(parents=True, exist_ok=True)

URLS: Dict[str, List[str]] = {
    "nina34": [
        "https://psl.noaa.gov/data/correlation/nina34.anom.data",
    ],
    "oni": [
        "https://psl.noaa.gov/data/correlation/oni.data",
    ],
    "dmi": [
        "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data",
    ],
    "soi": [
        "https://psl.noaa.gov/data/correlation/soi.data",
    ],
    "mjo_omi": [
        "https://psl.noaa.gov/mjo/mjoindex/omi.1x.txt",
    ],
}


def unduh_teks(nama: str, urls: List[str]) -> Tuple[str, str]:
    raw_f = OUT_DIR / f"raw_{nama}.txt"
    if raw_f.exists() and raw_f.stat().st_size > 100:
        txt = raw_f.read_text(encoding="utf-8", errors="replace")
        print(f"[LOKAL OK] {nama} <- {raw_f.name} ({len(txt)} byte)")
        return txt, urls[0]
    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (HydroML Research)"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                txt = resp.read().decode("utf-8", errors="replace")
            raw_f.write_text(txt, encoding="utf-8")
            print(f"[UNDUH OK] {nama} <- {url} ({len(txt)} byte)")
            return txt, url
        except Exception as e:
            last_err = e
            print(f"[GAGAL] {nama} <- {url}: {e}")
    raise RuntimeError(f"Gagal mengunduh {nama}: {last_err}")


def parse_psl_table(txt: str, col_name: str, missing_val: float = -99.0) -> pd.DataFrame:
    """Parse format standar tabel tahun x 12 bulan NOAA PSL (.data)."""
    rows = []
    for ln in txt.splitlines():
        parts = ln.strip().split()
        if len(parts) == 13:
            try:
                yr = int(parts[0])
                if 1850 <= yr <= 2030:
                    vals = [float(x) for x in parts[1:]]
                    for m_idx, v in enumerate(vals, 1):
                        if v <= missing_val or abs(v + 99.99) < 0.05 or abs(v + 999.0) < 1.0:
                            v = np.nan
                        rows.append({"tahun": yr, "bulan": m_idx, col_name: v})
            except ValueError:
                continue
    df = pd.DataFrame(rows)
    df["ym"] = pd.to_datetime(dict(year=df["tahun"], month=df["bulan"], day=1))
    return df[["ym", col_name]].sort_values("ym").reset_index(drop=True)


def parse_omi_daily(txt: str) -> pd.DataFrame:
    """Parse NOAA PSL OMI harian: year month day pc1 pc2 amp -> agregasi bulanan."""
    rows = []
    for ln in txt.splitlines():
        parts = ln.strip().split()
        if len(parts) >= 6:
            try:
                yr, mo, dy = int(parts[0]), int(parts[1]), int(parts[2])
                if len(parts) == 6:
                    pc1, pc2, amp = float(parts[3]), float(parts[4]), float(parts[5])
                else:
                    pc1, pc2, amp = float(parts[4]), float(parts[5]), float(parts[6])
                if 1970 <= yr <= 2030 and abs(amp) < 50:
                    rows.append({"tahun": yr, "bulan": mo, "mjo_pc1": pc1, "mjo_pc2": pc2, "mjo_amp": amp})
            except ValueError:
                continue
    df = pd.DataFrame(rows)
    agg = df.groupby(["tahun", "bulan"], as_index=False).agg(
        mjo_pc1=("mjo_pc1", "mean"),
        mjo_pc2=("mjo_pc2", "mean"),
        mjo_amp=("mjo_amp", "mean"),
        mjo_n_hari=("mjo_amp", "count"),
    )
    agg["ym"] = pd.to_datetime(dict(year=agg["tahun"], month=agg["bulan"], day=1))
    return agg[["ym", "mjo_pc1", "mjo_pc2", "mjo_amp", "mjo_n_hari"]].sort_values("ym").reset_index(drop=True)


def main() -> None:
    meta = {"tanggal_unduh": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "sumber": {}}

    txt_n34, u_n34 = unduh_teks("nina34", URLS["nina34"])
    txt_oni, u_oni = unduh_teks("oni", URLS["oni"])
    txt_dmi, u_dmi = unduh_teks("dmi", URLS["dmi"])
    txt_soi, u_soi = unduh_teks("soi", URLS["soi"])
    txt_omi, u_omi = unduh_teks("mjo_omi", URLS["mjo_omi"])

    meta["sumber"] = {
        "nina34": u_n34,
        "oni": u_oni,
        "dmi": u_dmi,
        "soi": u_soi,
        "mjo_omi": u_omi,
    }

    df_n34 = parse_psl_table(txt_n34, "nino34", missing_val=-90.0)
    df_oni = parse_psl_table(txt_oni, "oni", missing_val=-90.0)
    df_dmi = parse_psl_table(txt_dmi, "dmi", missing_val=-900.0)
    df_soi = parse_psl_table(txt_soi, "soi", missing_val=-90.0)
    df_omi = parse_omi_daily(txt_omi)

    df = df_n34.merge(df_oni, on="ym", how="outer")
    df = df.merge(df_dmi, on="ym", how="outer")
    df = df.merge(df_soi, on="ym", how="outer")
    df = df.merge(df_omi, on="ym", how="outer")
    df = df.sort_values("ym").reset_index(drop=True)

    # Filter rentang 2010-2023 agar mencakup seluruh lag pra-2013 hingga akhir 2022
    df_sub = df[(df["ym"] >= "2010-01-01") & (df["ym"] <= "2023-12-01")].copy()
    out_csv = OUT_DIR / "indeks_iklim_bulanan_2010_2023.csv"
    df_sub.to_csv(out_csv, index=False)

    # Verifikasi wajib: El Nino 2015 (Nov-Des 2015) & La Nina 2020-2021 (Nov 2020 - Jan 2021)
    el15 = df_sub[df_sub["ym"].isin(["2015-10-01", "2015-11-01", "2015-12-01"])]
    la20 = df_sub[df_sub["ym"].isin(["2020-11-01", "2020-12-01", "2021-01-01"])]
    print("\n=== VERIFIKASI EL NINO 2015 (harus Nino3.4/ONI > +2.0, SOI negatif) ===")
    print(el15[["ym", "nino34", "oni", "dmi", "soi", "mjo_amp"]].to_string(index=False))
    print("\n=== VERIFIKASI LA NINA 2020-2021 (harus Nino3.4/ONI < -1.0, SOI positif) ===")
    print(la20[["ym", "nino34", "oni", "dmi", "soi", "mjo_amp"]].to_string(index=False))

    # Cek missing pada 2012-2022
    chk = df_sub[(df_sub["ym"] >= "2012-01-01") & (df_sub["ym"] <= "2022-12-01")]
    print("\n=== JUMLAH NaN 2012-2022 (132 bulan) ===")
    print(chk[["nino34", "oni", "dmi", "soi", "mjo_amp"]].isna().sum().to_dict())

    (OUT_DIR / "meta_unduh_iklim.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[SELESAI] Tersimpan -> {out_csv} ({len(df_sub)} bulan)")


if __name__ == "__main__":
    main()
