"""
Pengolah Poligon DAS Citarum Hulu (Nanjung) -> Bobot Luas Irisan 42 Sel IMERG & Peta Validasi
=============================================================================================
Fungsi:
1. Membaca poligon DAS Citarum Hulu di atas PDA Nanjung (.geojson / .shp / .gpkg).
2. Menghitung luas poligon (km2, proyeksi UTM Zone 48S EPSG:32748) & memeriksa apakah ~1.718 km2.
3. Memastikan kotak unduhan 6x7 sel IMERG (lat -7.30..-6.70, lon 107.30..108.00) mencakup 100% poligon.
4. Menghitung bobot luas irisan tiap sel 0.1 deg terhadap poligon DAS, serta bobot sub-zona
   hulu / tengah / hilir berdasarkan tertil jarak ke outlet PDA Nanjung di dalam poligon.
5. Menyimpan `bobot_sel_das.csv` (dipakai langsung oleh `download_imerg_v07_halfhourly_wib.py --bobot-csv`)
   dan membuat peta PNG: poligon DAS, titik Nanjung, dan 42 sel IMERG beserta % bobotnya.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

# Koordinat resmi outlet PDA Nanjung
NANJUNG_LAT = -6.941712503936881
NANJUNG_LON = 107.53616744291782

# Grid IMERG 8x9 = 72 sel (pusat sel 0.1 deg -> tepi sel +-0.05 deg: -7.40..-6.60 LS, 107.20..108.10 BT)
LAT_CENTERS = np.round(-7.35 + 0.1 * np.arange(8), 2)   # 8 sel: -7.35 .. -6.65
LON_CENTERS = np.round(107.25 + 0.1 * np.arange(9), 2)  # 9 sel: 107.25 .. 108.05


def buat_peta_grid_tanpa_poligon(out_png: Path) -> None:
    """Peta referensi 42 sel IMERG + titik PDA Nanjung (sambil menunggu berkas poligon DAS resmi)."""
    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)

    # Gambar 42 sel grid 0.1 deg
    for r, lat_c in enumerate(LAT_CENTERS):
        for c, lon_c in enumerate(LON_CENTERS):
            rect = patches.Rectangle(
                (lon_c - 0.05, lat_c - 0.05), 0.1, 0.1,
                linewidth=0.9, edgecolor="#2c5282", facecolor="#ebf8ff", alpha=0.65,
            )
            ax.add_patch(rect)
            ax.text(
                lon_c, lat_c, f"r{r},c{c}\n({lat_c:.2f},{lon_c:.2f})",
                ha="center", va="center", fontsize=6.5, color="#1a365d",
            )

    # Titik outlet PDA Nanjung
    ax.scatter([NANJUNG_LON], [NANJUNG_LAT], c="red", s=110, marker="^", zorder=5, label="PDA Nanjung (-6.9416, 107.5363)")
    ax.annotate(
        "PDA Nanjung\n(Outlet DAS)", (NANJUNG_LON, NANJUNG_LAT),
        xytext=(NANJUNG_LON - 0.16, NANJUNG_LAT + 0.08),
        fontsize=8.5, fontweight="bold", color="darkred",
        arrowprops=dict(arrowstyle="->", color="darkred", lw=1.2),
    )

    ax.set_xlim(107.15, 108.15)
    ax.set_ylim(-7.45, -6.55)
    ax.set_xlabel("Bujur (°E)")
    ax.set_ylabel("Lintang (°S)")
    ax.set_title(
        "Grid Unduhan IMERG 8×9 (72 Sel, 6,6–7,4° LS & 107,2–108,1° BT) & Titik PDA Nanjung",
        fontsize=10.5, fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.set_aspect("equal", adjustable="box")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Peta referensi 42 sel + Nanjung disimpan ke: {out_png}")


def proses_dengan_poligon(poly_path: Path, out_csv: Path, out_png: Path) -> None:
    """Hitung luas DAS, cek cakupan 42 sel, hitung bobot irisan + hulu/tengah/hilir, dan buat peta."""
    import geopandas as gpd
    from shapely.geometry import Point, box

    gdf = gpd.read_file(poly_path)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    gdf_wgs = gdf.to_crs(epsg=4326)
    das_wgs = gdf_wgs.unary_union

    # Proyeksi metrik UTM Zone 48S (EPSG:32748) untuk luas akurat dalam km2
    das_utm = gpd.GeoSeries([das_wgs], crs="EPSG:4326").to_crs(epsg=32748).iloc[0]
    luas_das_km2 = das_utm.area / 1e6
    print(f"[POLIGON DAS] Luas terhitung = {luas_das_km2:.1f} km2 (target referensi ~1.718 km2).")

    # Cek cakupan kotak 6x7 sel
    kotak_wgs = box(LON_CENTERS[0] - 0.05, LAT_CENTERS[0] - 0.05, LON_CENTERS[-1] + 0.05, LAT_CENTERS[-1] + 0.05)
    kotak_utm = gpd.GeoSeries([kotak_wgs], crs="EPSG:4326").to_crs(epsg=32748).iloc[0]
    fraksi_tercakup = das_utm.intersection(kotak_utm).area / das_utm.area
    print(f"[CAKUPAN KOTAK 6x7] {100.0 * fraksi_tercakup:.2f}% wilayah poligon DAS tercakup dalam kotak 42 sel.")
    if fraksi_tercakup < 0.999:
        print("[PERINGATAN] Ada bagian poligon DAS di luar kotak 6x7! Perluas LON_I0..I1 / LAT_I0..I1 sebelum unduh.")

    # Titik Nanjung dalam UTM untuk pembagian hulu/tengah/hilir berdasarkan jarak ke outlet
    nanjung_utm = gpd.GeoSeries([Point(NANJUNG_LON, NANJUNG_LAT)], crs="EPSG:4326").to_crs(epsg=32748).iloc[0]

    rows = []
    for r, lat_c in enumerate(LAT_CENTERS):
        for c, lon_c in enumerate(LON_CENTERS):
            cell_wgs = box(lon_c - 0.05, lat_c - 0.05, lon_c + 0.05, lat_c + 0.05)
            cell_utm = gpd.GeoSeries([cell_wgs], crs="EPSG:4326").to_crs(epsg=32748).iloc[0]
            inter = das_utm.intersection(cell_utm)
            area_km2 = inter.area / 1e6
            dist_km = inter.centroid.distance(nanjung_utm) / 1e3 if area_km2 > 0 else np.nan
            rows.append({
                "cell_col": f"c_r{r}_c{c}",
                "r": r, "c": c,
                "lat": float(lat_c), "lon": float(lon_c),
                "luas_irisan_km2": round(area_km2, 4),
                "bobot_das": area_km2 / das_utm.area if das_utm.area > 0 else 0.0,
                "jarak_nanjung_km": round(dist_km, 2) if np.isfinite(dist_km) else np.nan,
            })

    df_w = pd.DataFrame(rows)
    # Bagi sel aktif menjadi Hilir / Tengah / Hulu berdasarkan tertil jarak centroid irisan dari Nanjung
    aktif = df_w["luas_irisan_km2"] > 0
    q33, q67 = np.nanpercentile(df_w.loc[aktif, "jarak_nanjung_km"], [33.33, 66.67])
    for zona, cond in [
        ("hilir", aktif & (df_w["jarak_nanjung_km"] <= q33)),
        ("tengah", aktif & (df_w["jarak_nanjung_km"] > q33) & (df_w["jarak_nanjung_km"] <= q67)),
        ("hulu", aktif & (df_w["jarak_nanjung_km"] > q67)),
    ]:
        tot_z = df_w.loc[cond, "luas_irisan_km2"].sum()
        df_w[f"bobot_{zona}"] = np.where(cond & (tot_z > 0), df_w["luas_irisan_km2"] / max(tot_z, 1e-9), 0.0)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_w.to_csv(out_csv, index=False)
    print(f"Bobot 42 sel disimpan ke: {out_csv} (sel aktif={int(aktif.sum())}/42).")

    # Buat peta lengkap: poligon DAS + 42 sel + % bobot + titik Nanjung
    fig, ax = plt.subplots(figsize=(9.5, 7.5), dpi=150)
    for _, rw in df_w.iterrows():
        w_pct = 100.0 * rw["bobot_das"]
        fc = "#bee3f8" if w_pct > 0 else "#f7fafc"
        rect = patches.Rectangle(
            (rw["lon"] - 0.05, rw["lat"] - 0.05), 0.1, 0.1,
            linewidth=0.8, edgecolor="#4a5568", facecolor=fc, alpha=min(0.25 + 0.06 * w_pct, 0.85),
        )
        ax.add_patch(rect)
        if w_pct >= 0.05:
            ax.text(rw["lon"], rw["lat"], f"{w_pct:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1a365d")
        else:
            ax.text(rw["lon"], rw["lat"], "0%", ha="center", va="center", fontsize=6.5, color="#a0aec0")

    gdf_wgs.boundary.plot(ax=ax, color="#c53030", linewidth=2.0, label=f"Poligon DAS ({luas_das_km2:.0f} km²)")
    ax.scatter([NANJUNG_LON], [NANJUNG_LAT], c="black", s=110, marker="^", zorder=6, label="PDA Nanjung")
    ax.set_xlim(107.15, 108.15)
    ax.set_ylim(-7.45, -6.55)
    ax.set_xlabel("Bujur (°E)")
    ax.set_ylabel("Lintang (°S)")
    ax.set_title(f"Poligon DAS Citarum Hulu ({luas_das_km2:.1f} km²), PDA Nanjung, & Bobot Irisan 72 Sel IMERG (8×9)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower left")
    ax.set_aspect("equal", adjustable="box")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Peta poligon DAS + 42 sel disimpan ke: {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hitung bobot luas irisan poligon DAS Citarum Hulu terhadap 42 sel IMERG.")
    parser.add_argument("--polygon", type=str, default=None, help="Path berkas poligon DAS (.geojson / .shp / .gpkg)")
    parser.add_argument("--out-csv", default=r"D:\7. Machine Learning Hidrologi\proyek_v2\results\bobot_sel_das.csv")
    parser.add_argument("--out-png", default=r"D:\7. Machine Learning Hidrologi\proyek_v2\results\plots\peta_grid_72sel_nanjung.png")
    args = parser.parse_args()

    if args.polygon:
        proses_dengan_poligon(Path(args.polygon), Path(args.out_csv), Path(args.out_png))
    else:
        buat_peta_grid_tanpa_poligon(Path(args.out_png))


if __name__ == "__main__":
    main()
