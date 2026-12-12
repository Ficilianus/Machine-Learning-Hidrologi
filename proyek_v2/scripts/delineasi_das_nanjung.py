"""
Delineasi DAS Citarum Hulu di Atas PDA Nanjung dari DEM SRTM 30m + Perbandingan HydroBASINS L12
===============================================================================================
- Outlet resmi PDA Nanjung dari config.yaml (-6.941712503936881, 107.53616744291782)
- Snap outlet ke alur sungai utama Citarum (akumulasi aliran besar) + laporkan jarak geser (m)
- Periksa luas DAS terhadap referensi resmi 1.718 km2 dan HydroBASINS Level 12
- Jika selisih luas <= 10%, hitung bobot luas irisan 72 sel IMERG (8x9) & hulu/tengah/hilir
- Buat peta lengkap: poligon DAS SRTM 30m, poligon HydroBASINS L12, titik Nanjung (asli & snap),
  dan 72 sel IMERG beserta % bobot luas irisan.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import yaml
from pysheds.grid import Grid
from rasterio.features import shapes
from rasterio.mask import mask as rio_mask
from rasterio.merge import merge as rio_merge
from shapely.geometry import Point, box, shape
from shapely.ops import unary_union

ROOT_V2 = Path(__file__).resolve().parent.parent
GEO_DIR = Path(r"D:\7. Machine Learning Hidrologi\dataset\geospasial")
SRTM_DIR = GEO_DIR / "srtm_30m"
HYBAS_DIR = GEO_DIR / "hydrobasins"

# Grid IMERG 8x9 = 72 sel (-7.40..-6.60 LS, 107.20..108.10 BT)
LAT_CENTERS = np.round(-7.35 + 0.1 * np.arange(8), 2)
LON_CENTERS = np.round(107.25 + 0.1 * np.arange(9), 2)


def _mozaik_dan_potong_srtm(out_tif: Path) -> Path:
    if out_tif.exists():
        print(f"[SRTM] Memakai mozaik terpotong yang sudah ada: {out_tif.name}", flush=True)
        return out_tif
    hgts = sorted(SRTM_DIR.glob("*.hgt"))
    if not hgts:
        raise FileNotFoundError(f"Tidak ada berkas .hgt di {SRTM_DIR}")
    srcs = [rasterio.open(h) for h in hgts]
    # Potong langsung saat merge ke area Citarum Hulu (-7.42..-6.58, 107.18..108.12)
    mosaic, out_trans = rio_merge(srcs, bounds=(107.18, -7.42, 108.12, -6.58))
    out_meta = srcs[0].meta.copy()
    for s in srcs:
        s.close()

    out_meta.update({
        "driver": "GTiff",
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": out_trans,
        "crs": "EPSG:4326",
        "nodata": -32768,
    })
    with rasterio.open(out_tif, "w", **out_meta) as dst:
        dst.write(mosaic)
    print(f"[SRTM] Mozaik terpotong siap: {out_tif.name} shape={mosaic.shape}", flush=True)
    return out_tif


def delineasi_srtm(dem_tif: Path, lat_out: float, lon_out: float) -> dict:
    grid = Grid.from_raster(str(dem_tif))
    dem = grid.read_raster(str(dem_tif))

    print("[PYSHEDS] Mengisi pit, depresi, dan area datar (resolve_flats)...")
    pit_filled = grid.fill_pits(dem)
    flooded = grid.fill_depressions(pit_filled)
    inflated = grid.resolve_flats(flooded)

    dirmap = (64, 128, 1, 2, 4, 8, 16, 32)
    fdir = grid.flowdir(inflated, dirmap=dirmap)
    acc = grid.accumulation(fdir, dirmap=dirmap)

    # Snap outlet ke alur sungai utama Citarum:
    # Cari sel dengan akumulasi aliran terbesar di dalam radius pencarian kecil (maks ~1000 m = 0.009 deg)
    # yang memiliki acc >= 500.000 sel (~450 km2+) agar pasti masuk batang utama Citarum, bukan anak sungai.
    affine = grid.affine
    col_orig, row_orig = ~affine * (lon_out, lat_out)
    r0, c0 = int(round(row_orig)), int(round(col_orig))
    acc_arr = np.asarray(acc)
    h, w = acc_arr.shape

    best_r, best_c, best_acc = r0, c0, float(acc_arr[r0, c0])
    chosen_radius_px = 0
    for rad in (5, 10, 15, 25, 40):
        r_lo, r_hi = max(0, r0 - rad), min(h, r0 + rad + 1)
        c_lo, c_hi = max(0, c0 - rad), min(w, c0 + rad + 1)
        sub = acc_arr[r_lo:r_hi, c_lo:c_hi]
        idx_max = np.unravel_index(int(np.argmax(sub)), sub.shape)
        val_max = float(sub[idx_max])
        if val_max >= 500_000:
            best_r = r_lo + idx_max[0]
            best_c = c_lo + idx_max[1]
            best_acc = val_max
            chosen_radius_px = rad
            break

    # Koordinat pusat sel hasil snap
    lon_snap, lat_snap = affine * (best_c + 0.5, best_r + 0.5)
    pt_orig_utm = gpd.GeoSeries([Point(lon_out, lat_out)], crs="EPSG:4326").to_crs(epsg=32748).iloc[0]
    pt_snap_utm = gpd.GeoSeries([Point(lon_snap, lat_snap)], crs="EPSG:4326").to_crs(epsg=32748).iloc[0]
    jarak_snap_m = float(pt_orig_utm.distance(pt_snap_utm))
    print(
        f"[SNAP OUTLET] Asli=({lat_out:.6f}, {lon_out:.6f}) -> Snap=({lat_snap:.6f}, {lon_snap:.6f}) | "
        f"Jarak geser = {jarak_snap_m:.1f} m (radius {chosen_radius_px} piksel) | acc = {best_acc:,.0f} sel"
    )

    # Delineasi DAS tepat pada indeks piksel hasil snap (xytype="index" agar tidak meleset 0.5 piksel)
    catch = grid.catchment(x=best_c, y=best_r, fdir=fdir, dirmap=dirmap, xytype="index")
    catch_arr = np.asarray(catch).astype(np.uint8)

    polys = [shape(geom) for geom, val in shapes(catch_arr, transform=affine) if val == 1]
    das_wgs = unary_union(polys)
    if das_wgs.geom_type == "MultiPolygon":
        das_wgs = max(das_wgs.geoms, key=lambda g: g.area)

    das_utm = gpd.GeoSeries([das_wgs], crs="EPSG:4326").to_crs(epsg=32748).iloc[0]
    luas_km2 = float(das_utm.area / 1e6)
    print(f"[SRTM 30m] Luas DAS terdelineasi = {luas_km2:.1f} km2")

    return {
        "geom_wgs": das_wgs,
        "geom_utm": das_utm,
        "luas_km2": luas_km2,
        "lat_snap": float(lat_snap),
        "lon_snap": float(lon_snap),
        "jarak_snap_m": jarak_snap_m,
        "acc_snap_cells": best_acc,
    }


def ekstrak_hydrobasins_l12(lat_out: float, lon_out: float) -> dict | None:
    shps = list(HYBAS_DIR.glob("hybas_*_lev12_v1c*.shp"))
    if not shps:
        print("[HydroBASINS] Shapefile tidak ditemukan.")
        return None

    pt = Point(lon_out, lat_out)
    # Baca hanya bounding box Jawa Barat agar cepat
    gdf = gpd.read_file(shps[0], bbox=(106.5, -8.0, 109.0, -6.0))
    if gdf.empty:
        print(f"[HydroBASINS] Tidak ada poligon di bbox Jawa Barat pada {shps[0].name}!")
        return None

    hit = gdf[gdf.contains(pt)]
    if hit.empty:
        # Cari sub-DAS terdekat
        gdf_utm = gdf.to_crs(epsg=32748)
        pt_utm = gpd.GeoSeries([pt], crs="EPSG:4326").to_crs(epsg=32748).iloc[0]
        idx_min = gdf_utm.distance(pt_utm).idxmin()
        seed_id = int(gdf.loc[idx_min, "HYBAS_ID"])
    else:
        seed_id = int(hit.iloc[0]["HYBAS_ID"])

    # Telusuri semua sub-DAS hulu dari seed_id via NEXT_DOWN
    upstream = {seed_id}
    frontier = {seed_id}
    while frontier:
        children = set(gdf.loc[gdf["NEXT_DOWN"].isin(frontier), "HYBAS_ID"].astype(int))
        new_nodes = children - upstream
        upstream |= new_nodes
        frontier = new_nodes

    sub_gdf = gdf[gdf["HYBAS_ID"].isin(upstream)].copy()
    hb_wgs = unary_union(sub_gdf.geometry)
    hb_utm = gpd.GeoSeries([hb_wgs], crs="EPSG:4326").to_crs(epsg=32748).iloc[0]
    luas_km2 = float(hb_utm.area / 1e6)
    print(f"[HydroBASINS L12] Seed={seed_id} | {len(upstream)} sub-DAS hulu | Luas = {luas_km2:.1f} km2")
    return {
        "seed_id": seed_id,
        "n_subdas": len(upstream),
        "geom_wgs": hb_wgs,
        "geom_utm": hb_utm,
        "luas_km2": luas_km2,
    }


def main() -> None:
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    pos = cfg["skenario_waktu"]["pos_nanjung"]
    lat_out = float(pos["lat"])
    lon_out = float(pos["lon"])
    luas_resmi = float(pos["luas_das_resmi_km2"])

    dem_tif = SRTM_DIR / "srtm_citarum_crop.tif"
    _mozaik_dan_potong_srtm(dem_tif)
    res_srtm = delineasi_srtm(dem_tif, lat_out, lon_out)
    res_hb = ekstrak_hydrobasins_l12(lat_out, lon_out)

    # Simpan poligon GeoJSON
    srtm_gj = GEO_DIR / "das_citarum_nanjung_srtm30m.geojson"
    gpd.GeoDataFrame(
        [{"sumber": "SRTM_30m_pysheds", "luas_km2": round(res_srtm["luas_km2"], 2), "jarak_snap_m": round(res_srtm["jarak_snap_m"], 1)}],
        geometry=[res_srtm["geom_wgs"]], crs="EPSG:4326",
    ).to_file(srtm_gj, driver="GeoJSON")

    selisih_srtm_pct = 100.0 * (res_srtm["luas_km2"] - luas_resmi) / luas_resmi
    lolos_10pct = abs(selisih_srtm_pct) <= 10.0

    iou_hb = None
    selisih_hb_pct = None
    if res_hb is not None:
        hb_gj = GEO_DIR / "das_citarum_nanjung_hydrobasins12.geojson"
        gpd.GeoDataFrame(
            [{"sumber": "HydroBASINS_L12", "luas_km2": round(res_hb["luas_km2"], 2), "n_subdas": res_hb["n_subdas"]}],
            geometry=[res_hb["geom_wgs"]], crs="EPSG:4326",
        ).to_file(hb_gj, driver="GeoJSON")
        inter_a = res_srtm["geom_utm"].intersection(res_hb["geom_utm"]).area
        union_a = res_srtm["geom_utm"].union(res_hb["geom_utm"]).area
        iou_hb = float(inter_a / union_a) if union_a > 0 else 0.0
        selisih_hb_pct = 100.0 * (res_hb["luas_km2"] - luas_resmi) / luas_resmi

    # Cek cakupan kotak 8x9 (72 sel)
    kotak_wgs = box(LON_CENTERS[0] - 0.05, LAT_CENTERS[0] - 0.05, LON_CENTERS[-1] + 0.05, LAT_CENTERS[-1] + 0.05)
    kotak_utm = gpd.GeoSeries([kotak_wgs], crs="EPSG:4326").to_crs(epsg=32748).iloc[0]
    fraksi_tercakup = float(res_srtm["geom_utm"].intersection(kotak_utm).area / res_srtm["geom_utm"].area)

    # Hitung bobot 72 sel & hulu/tengah/hilir berdasarkan jarak ke outlet Nanjung
    nanjung_utm = gpd.GeoSeries([Point(res_srtm["lon_snap"], res_srtm["lat_snap"])], crs="EPSG:4326").to_crs(epsg=32748).iloc[0]
    rows = []
    for r, lat_c in enumerate(LAT_CENTERS):
        for c, lon_c in enumerate(LON_CENTERS):
            cell_wgs = box(lon_c - 0.05, lat_c - 0.05, lon_c + 0.05, lat_c + 0.05)
            cell_utm = gpd.GeoSeries([cell_wgs], crs="EPSG:4326").to_crs(epsg=32748).iloc[0]
            inter = res_srtm["geom_utm"].intersection(cell_utm)
            area_km2 = inter.area / 1e6
            dist_km = inter.centroid.distance(nanjung_utm) / 1e3 if area_km2 > 0 else np.nan
            rows.append({
                "cell_col": f"c_r{r}_c{c}", "r": r, "c": c,
                "lat": float(lat_c), "lon": float(lon_c),
                "luas_irisan_km2": round(area_km2, 4),
                "bobot_das": area_km2 / (res_srtm["geom_utm"].area / 1e6),
                "jarak_nanjung_km": round(dist_km, 2) if np.isfinite(dist_km) else np.nan,
            })
    df_w = pd.DataFrame(rows)
    aktif = df_w["luas_irisan_km2"] > 0
    q33, q67 = np.nanpercentile(df_w.loc[aktif, "jarak_nanjung_km"], [33.33, 66.67])
    for zona, cond in [
        ("hilir", aktif & (df_w["jarak_nanjung_km"] <= q33)),
        ("tengah", aktif & (df_w["jarak_nanjung_km"] > q33) & (df_w["jarak_nanjung_km"] <= q67)),
        ("hulu", aktif & (df_w["jarak_nanjung_km"] > q67)),
    ]:
        tot_z = df_w.loc[cond, "luas_irisan_km2"].sum()
        df_w[f"bobot_{zona}"] = np.where(cond & (tot_z > 0), df_w["luas_irisan_km2"] / max(tot_z, 1e-9), 0.0)

    bobot_csv = ROOT_V2 / "results" / "bobot_sel_das_72.csv"
    if lolos_10pct:
        df_w.to_csv(bobot_csv, index=False)
        print(f"[LOLOS <=10%] Bobot 72 sel disimpan ke {bobot_csv} (sel aktif={int(aktif.sum())}/72).")
    else:
        print(f"[PERINGATAN >10%] Selisih luas SRTM {selisih_srtm_pct:+.2f}% melampaui 10% -> bobot TIDAK dipaksakan!")

    # Buat peta lengkap: SRTM 30m, HydroBASINS L12, titik Nanjung (asli & snap), 72 sel + % bobot
    out_png = ROOT_V2 / "results" / "plots" / "peta_das_citarum_nanjung_72sel.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 8.5), dpi=160)
    for _, rw in df_w.iterrows():
        w_pct = 100.0 * rw["bobot_das"]
        fc = "#bee3f8" if w_pct > 0 else "#f7fafc"
        rect = patches.Rectangle(
            (rw["lon"] - 0.05, rw["lat"] - 0.05), 0.1, 0.1,
            linewidth=0.75, edgecolor="#4a5568", facecolor=fc, alpha=min(0.20 + 0.07 * w_pct, 0.85),
        )
        ax.add_patch(rect)
        if w_pct >= 0.05:
            ax.text(rw["lon"], rw["lat"], f"{w_pct:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1a365d")
        else:
            ax.text(rw["lon"], rw["lat"], "0%", ha="center", va="center", fontsize=6.0, color="#a0aec0")

    gpd.GeoSeries([res_srtm["geom_wgs"]], crs="EPSG:4326").boundary.plot(
        ax=ax, color="#c53030", linewidth=2.2, label=f"DAS SRTM 30m ({res_srtm['luas_km2']:.1f} km², {selisih_srtm_pct:+.1f}% vs 1.718)"
    )
    if res_hb is not None:
        gpd.GeoSeries([res_hb["geom_wgs"]], crs="EPSG:4326").boundary.plot(
            ax=ax, color="#2f855a", linewidth=1.6, linestyle="--", label=f"HydroBASINS L12 ({res_hb['luas_km2']:.1f} km², IoU={iou_hb:.2f})"
        )

    ax.scatter([lon_out], [lat_out], c="black", s=90, marker="^", zorder=7, label="Pos Nanjung (resmi)")
    ax.scatter([res_srtm["lon_snap"]], [res_srtm["lat_snap"]], c="gold", edgecolor="black", s=70, marker="o", zorder=8,
               label=f"Outlet snap ({res_srtm['jarak_snap_m']:.0f} m)")
    ax.set_xlim(107.15, 108.15)
    ax.set_ylim(-7.45, -6.55)
    ax.set_xlabel("Bujur (°E)")
    ax.set_ylabel("Lintang (°S)")
    ax.set_title(
        f"DAS Citarum Hulu di Atas Pos Nanjung (SRTM 30m vs HydroBASINS L12) & 72 Sel IMERG (8×9)\n"
        f"Cakupan kotak 8×9 = {100*fraksi_tercakup:.2f}% | Sel aktif = {int(aktif.sum())}/72",
        fontsize=10.5, fontweight="bold",
    )
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.92)
    ax.set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close(fig)

    ringkasan = {
        "pos_nanjung_resmi": {"lat": lat_out, "lon": lon_out},
        "outlet_snap": {"lat": res_srtm["lat_snap"], "lon": res_srtm["lon_snap"], "jarak_geser_m": round(res_srtm["jarak_snap_m"], 2)},
        "luas_resmi_km2": luas_resmi,
        "srtm_30m": {"luas_km2": round(res_srtm["luas_km2"], 2), "selisih_vs_resmi_pct": round(selisih_srtm_pct, 2), "lolos_batas_10pct": lolos_10pct},
        "hydrobasins_l12": None if res_hb is None else {
            "luas_km2": round(res_hb["luas_km2"], 2), "selisih_vs_resmi_pct": round(selisih_hb_pct, 2),
            "n_subdas": res_hb["n_subdas"], "iou_vs_srtm": round(iou_hb, 4),
        },
        "kotak_8x9_cakupan_pct": round(100.0 * fraksi_tercakup, 3),
        "sel_aktif_dari_72": int(aktif.sum()),
        "bobot_csv": str(bobot_csv) if lolos_10pct else None,
        "peta_png": str(out_png),
    }
    ring_path = ROOT_V2 / "results" / "delineasi_das_ringkasan.json"
    ring_path.write_text(json.dumps(ringkasan, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== RINGKASAN DELINEASI DAS ===")
    print(json.dumps(ringkasan, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
