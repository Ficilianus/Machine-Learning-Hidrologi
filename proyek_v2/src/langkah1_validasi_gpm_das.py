"""
Langkah 1 — Validasi Penuh 2013-2022: Hujan Berbobot Poligon DAS vs Kotak 72 Sel vs gpm_mm Lama
Hard gate: jika selisih luas > 10% atau korelasi tahunan < 0.90, BERHENTI dan laporkan.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_V2 = Path(__file__).resolve().parent.parent
IMERG_DIR = Path(r"D:\7. Machine Learning Hidrologi\dataset\dataset debit n curah hujan\imerg_v07_halfhourly")
GPM_LAMA = Path(r"D:\7. Machine Learning Hidrologi\dataset\dataset debit n curah hujan\merged_MA_PUBDEB_GPM_clean.csv")
DELIN_JSON = ROOT_V2 / "results" / "delineasi_das_ringkasan.json"


def _metrik(a: pd.Series, b: pd.Series) -> dict:
    d = a - b
    return {
        "n": int(len(a)),
        "r": round(float(a.corr(b)), 4),
        "bias": round(float(d.mean()), 3),
        "MAE": round(float(d.abs().mean()), 3),
        "total_a": round(float(a.sum()), 1),
        "total_b": round(float(b.sum()), 1),
        "rasio_total": round(float(a.sum() / max(b.sum(), 1e-6)), 4),
    }


def main() -> None:
    dfs = []
    for yr in range(2013, 2023):
        p = IMERG_DIR / f"imerg_v07_final_AB_{yr}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Berkas hilang: {p}")
        dfs.append(pd.read_csv(p))

    df_all = pd.concat(dfs, ignore_index=True)
    df_all["tanggal"] = pd.to_datetime(df_all["tanggal"])
    n_dup = int(df_all["tanggal"].duplicated().sum())
    df_all = df_all.sort_values("tanggal").drop_duplicates("tanggal").reset_index(drop=True)

    # Simpan berkas gabungan bersih 2013-2022
    out_merged = IMERG_DIR / "imerg_v07_final_AB_2013_2022_das.csv"
    df_all.to_csv(out_merged, index=False)

    # Cek kualitas: NaN, duplikat, hari tanpa 48 granule
    kualitas = {
        "n_hari_total": int(len(df_all)),
        "tanggal_awal": str(df_all["tanggal"].min().date()),
        "tanggal_akhir": str(df_all["tanggal"].max().date()),
        "duplikat_tanggal": n_dup,
        "nan_gpm_A_mm": int(df_all["gpm_A_mm"].isna().sum()),
        "nan_gpm_B_mm": int(df_all["gpm_B_mm"].isna().sum()),
        "nan_gpm_A_hulu_mm": int(df_all["gpm_A_hulu_mm"].isna().sum()),
        "hari_tanpa_48_granule_A": int((df_all["gpm_A_n_steps_30m"] != 48).sum()),
        "hari_tanpa_48_granule_B": int((df_all["gpm_B_n_steps_30m"] != 48).sum()),
    }

    # Muat GPM lama
    df_old = pd.read_csv(GPM_LAMA)
    df_old["tanggal"] = pd.to_datetime(df_old["date"])
    df_old = df_old[["tanggal", "gpm_mm"]].dropna().drop_duplicates("tanggal")

    m = pd.merge(df_all, df_old, on="tanggal", how="inner")
    m["tahun"] = m["tanggal"].dt.year
    m["musim"] = np.where(m["tanggal"].dt.month.isin([11, 12, 1, 2, 3, 4]), "Hujan (Nov-Apr)", "Kemarau (Mei-Okt)")

    # Perbandingan keseluruhan
    overall = {
        "DAS_B_vs_gpm_lama": _metrik(m["gpm_B_mm"], m["gpm_mm"]),
        "Kotak72_B_vs_gpm_lama": _metrik(m["gpm_B_kotak_mm"], m["gpm_mm"]),
        "DAS_B_vs_Kotak72_B": _metrik(m["gpm_B_mm"], m["gpm_B_kotak_mm"]),
        "DAS_A_vs_Kotak72_A_full10yr": _metrik(df_all["gpm_A_mm"], df_all["gpm_A_kotak_mm"]),
    }

    # Per tahun
    per_tahun = {}
    min_r_tahunan = 1.0
    tahun_r_rendah = []
    for yr, g in m.groupby("tahun"):
        mt_das_lama = _metrik(g["gpm_B_mm"], g["gpm_mm"])
        mt_kot_lama = _metrik(g["gpm_B_kotak_mm"], g["gpm_mm"])
        mt_das_kot = _metrik(g["gpm_B_mm"], g["gpm_B_kotak_mm"])
        per_tahun[int(yr)] = {
            "DAS_B_vs_lama": mt_das_lama,
            "Kotak72_B_vs_lama": mt_kot_lama,
            "DAS_B_vs_Kotak72": mt_das_kot,
        }
        if mt_das_lama["r"] < min_r_tahunan:
            min_r_tahunan = mt_das_lama["r"]
        if mt_das_lama["r"] < 0.90:
            tahun_r_rendah.append((int(yr), mt_das_lama["r"]))

    # Per musim
    per_musim = {}
    for ms, g in m.groupby("musim"):
        per_musim[ms] = {
            "DAS_B_vs_lama": _metrik(g["gpm_B_mm"], g["gpm_mm"]),
            "Kotak72_B_vs_lama": _metrik(g["gpm_B_kotak_mm"], g["gpm_mm"]),
            "DAS_B_vs_Kotak72": _metrik(g["gpm_B_mm"], g["gpm_B_kotak_mm"]),
        }

    # Hari dengan selisih besar (> 20 mm) antara DAS_B vs gpm_lama
    m["diff_DAS_lama"] = m["gpm_B_mm"] - m["gpm_mm"]
    big = m[m["diff_DAS_lama"].abs() > 20.0].sort_values("tanggal")
    hari_selisih_besar = [
        {
            "tanggal": str(r["tanggal"].date()),
            "gpm_B_DAS_mm": round(float(r["gpm_B_mm"]), 2),
            "gpm_B_kotak_mm": round(float(r["gpm_B_kotak_mm"]), 2),
            "gpm_lama_mm": round(float(r["gpm_mm"]), 2),
            "selisih_DAS_minus_lama": round(float(r["diff_DAS_lama"]), 2),
        }
        for _, r in big.iterrows()
    ]

    # Info delineasi poligon DAS
    delin = json.loads(DELIN_JSON.read_text(encoding="utf-8"))
    luas_ok = abs(float(delin["srtm_30m"]["selisih_vs_resmi_pct"])) <= 10.0
    r_ok = len(tahun_r_rendah) == 0
    hard_gate_lulus = luas_ok and r_ok

    hasil = {
        "hard_gate_lulus": hard_gate_lulus,
        "luas_ok": luas_ok,
        "r_tahunan_ok": r_ok,
        "min_r_tahunan_DAS_vs_lama": min_r_tahunan,
        "tahun_r_dibawah_090": tahun_r_rendah,
        "delineasi_das": {
            "luas_srtm30m_km2": delin["srtm_30m"]["luas_km2"],
            "luas_resmi_km2": delin["luas_resmi_km2"],
            "selisih_luas_pct": delin["srtm_30m"]["selisih_vs_resmi_pct"],
            "jarak_geser_outlet_m": delin["outlet_snap"]["jarak_geser_m"],
            "peta_png": delin["peta_png"],
        },
        "kualitas_data": kualitas,
        "perbandingan_keseluruhan": overall,
        "perbandingan_per_tahun": per_tahun,
        "perbandingan_per_musim": per_musim,
        "n_hari_selisih_gt_20mm": len(hari_selisih_besar),
        "hari_selisih_gt_20mm": hari_selisih_besar,
    }

    out_json = ROOT_V2 / "results" / "langkah1_validasi_gpm_das.json"
    out_json.write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== LANGKAH 1: VALIDASI PENUH 2013-2022 ===")
    print("Kualitas:", kualitas)
    print("Overall DAS_B vs lama    :", overall["DAS_B_vs_gpm_lama"])
    print("Overall Kotak72_B vs lama:", overall["Kotak72_B_vs_gpm_lama"])
    print("Overall DAS_B vs Kotak72 :", overall["DAS_B_vs_Kotak72_B"])
    print("\nPer Tahun (DAS_B vs lama):")
    for yr, v in per_tahun.items():
        d = v["DAS_B_vs_lama"]
        k = v["Kotak72_B_vs_lama"]
        print(f"  {yr} (n={d['n']:3d}): DAS r={d['r']:.4f} bias={d['bias']:+.2f} MAE={d['MAE']:.2f} rasio={d['rasio_total']:.4f} | Kotak r={k['r']:.4f} MAE={k['MAE']:.2f}")
    print("\nPer Musim (DAS_B vs lama):")
    for ms, v in per_musim.items():
        d = v["DAS_B_vs_lama"]
        print(f"  {ms:<18} (n={d['n']:4d}): DAS r={d['r']:.4f} bias={d['bias']:+.2f} MAE={d['MAE']:.2f} rasio={d['rasio_total']:.4f}")
    print(f"\nHari selisih > 20 mm (n={len(hari_selisih_besar)}):")
    for h in hari_selisih_besar[:25]:
        print(" ", h)
    print(f"\nHARD GATE LULUS = {hard_gate_lulus} (luas_ok={luas_ok}, r_tahunan_ok={r_ok}, min_r={min_r_tahunan:.4f})")


if __name__ == "__main__":
    main()
