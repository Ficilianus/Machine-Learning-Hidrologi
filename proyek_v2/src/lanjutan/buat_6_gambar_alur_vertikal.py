"""
buat_6_gambar_alur_vertikal.py
==============================
Menghasilkan 6 file gambar diagram alur vertikal (gaya Draw.io krem-biru klasik,
300 dpi) secara terpisah untuk:
  1. EXP_part300_EnsBesar_NNLS (Ensemble NNLS 5 Model)
  2. EXP_part39_v2             (MLP FS4 v2 5-Seed + ERA5-Land v2)
  3. EXP_part96                (CatBoost FS2)
  4. EXP_part98                (MLP FS2 5-Seed)
  5. EXP_part294_Kratzert_LSTM (Kratzert LSTM 3-Seed Multi-Horizon)
  6. EXP_part298_XGB_Optuna_Mono (XGBoost Optuna Monotonic FS3)

Semua metrik (NSE OOF, 4-Fold ddof=1, KGE, PBIAS, RMSE_P90) dibaca langsung
dari berkas OOF aktual di disk agar 100% sinkron dengan hasil penelitian.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
import numpy as np
import pandas as pd
import yaml

ROOT = Path(r"D:\7. Machine Learning Hidrologi\proyek_v2")
PO = ROOT / "results" / "pred"
PL = ROOT / "results" / "lanjutan" / "pred"
OUT_DIR = ROOT / "results" / "naskah" / "gambar" / "alur_6_eksperimen"
ART_DIR = Path(r"C:\Users\LEGION\.gemini\antigravity\brain\f3d7d7ed-dec4-4ebd-bdd7-98097a94f3d0")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Hitung metrik eksak dari berkas OOF parquet di disk
# ---------------------------------------------------------------------------
def hitung_metrik_oof(path: Path, folds_cv: List[Dict]) -> Dict[str, float]:
    df = pd.read_parquet(path)
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    y = df["obs_h1"].to_numpy(dtype=float)
    p = df["pred_h1"].to_numpy(dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    df_ok = df.loc[ok].copy()
    y, p = y[ok], p[ok]

    def nse(yt, yp):
        denom = np.sum((yt - np.mean(yt)) ** 2)
        return float(1.0 - np.sum((yt - yp) ** 2) / denom) if denom > 0 else np.nan

    nse_oof = nse(y, p)
    # 4-Fold ddof=1 sesuai batas tanggal di config.yaml
    fs = []
    for fc in folds_cv:
        t0, t1 = pd.Timestamp(fc["val_awal"]), pd.Timestamp(fc["val_akhir"])
        m = (df_ok["tanggal"] >= t0) & (df_ok["tanggal"] <= t1)
        if m.sum() > 2:
            fs.append(nse(df_ok.loc[m, "obs_h1"].to_numpy(float), df_ok.loc[m, "pred_h1"].to_numpy(float)))
    f_mean = float(np.mean(fs)) if fs else nse_oof
    f_sd = float(np.std(fs, ddof=1)) if len(fs) > 1 else 0.0

    # KGE
    r = float(np.corrcoef(y, p)[0, 1]) if len(y) > 1 else np.nan
    alpha = float(np.std(p, ddof=1) / np.std(y, ddof=1)) if np.std(y, ddof=1) > 0 else np.nan
    beta = float(np.mean(p) / np.mean(y)) if np.mean(y) != 0 else np.nan
    kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))

    # PBIAS (%)
    pbias = float(100.0 * np.sum(p - y) / np.sum(y))

    # RMSE P90
    q90 = np.quantile(y, 0.90)
    m90 = y >= q90
    rmse_p90 = float(np.sqrt(np.mean((p[m90] - y[m90]) ** 2)))

    return {
        "n": int(len(y)),
        "nse_oof": nse_oof,
        "f_mean": f_mean,
        "f_sd": f_sd,
        "kge": kge,
        "pbias": pbias,
        "rmse_p90": rmse_p90,
    }


def muat_semua_metrik() -> Dict[str, Dict[str, Dict[str, float]]]:
    cfg_y = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    folds_cv = cfg_y["validasi"]["folds_cv"]
    peta_file = {
        "EXP_300": (
            PL / "EXP_part300_EnsBesar_NNLS_oof_A.parquet",
            PL / "EXP_part300_EnsBesar_NNLS_oof_B.parquet",
        ),
        "EXP_39v2": (
            PO / "EXP_part39_v2_FS4_oof_A.parquet",
            PO / "EXP_part39_v2_FS4_oof_B.parquet",
        ),
        "EXP_96": (
            PO / "EXP_part96_oof_A.parquet",
            PO / "EXP_part96_oof_B.parquet",
        ),
        "EXP_98": (
            PO / "EXP_part98_oof_A.parquet",
            PO / "EXP_part98_oof_B.parquet",
        ),
        "EXP_294": (
            PL / "EXP_part294_Kratzert_LSTM_oof_A.parquet",
            PL / "EXP_part294_Kratzert_LSTM_oof_B.parquet",
        ),
        "EXP_298": (
            PL / "EXP_part298_XGB_Optuna_Mono_oof_A.parquet",
            PL / "EXP_part298_XGB_Optuna_Mono_oof_B.parquet",
        ),
    }
    hasil = {}
    for k, (pa, pb) in peta_file.items():
        hasil[k] = {"A": hitung_metrik_oof(pa, folds_cv), "B": hitung_metrik_oof(pb, folds_cv)}
    return hasil


# ---------------------------------------------------------------------------
# 2. Primitif gambar bergaya Draw.io vertikal (krem-kuning + badge biru muda)
# ---------------------------------------------------------------------------
C_GRP_BG = "#FFF2CC"
C_GRP_EC = "#D6B656"
C_NODE_BG = "#FFE6CC"
C_NODE_EC = "#D79B00"
C_BADGE_BG = "#DAE8FC"
C_BADGE_EC = "#6C8EBF"
C_OK_BG = "#D5E8D4"
C_OK_EC = "#82B366"
C_FAIL_BG = "#F8CECC"
C_FAIL_EC = "#B85450"
C_TXT = "#1F2937"
C_ARR = "#2D3748"


def draw_group(ax, x, y, w, h, label, label_pos="top_left", label_w=2.4, label_h=0.42, fs=8.8):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0.0",
                          fc=C_GRP_BG, ec=C_GRP_EC, lw=1.25, zorder=1)
    ax.add_patch(rect)
    if label_pos == "top_center":
        lx = x + (w - label_w) / 2
        ly = y + h - label_h + 0.05
    elif label_pos == "top_right":
        lx = x + w - label_w - 0.15
        ly = y + h - label_h - 0.12
    else:  # top_left
        lx = x + 0.15
        ly = y + h - label_h - 0.12
    badge = FancyBboxPatch((lx, ly), label_w, label_h, boxstyle="square,pad=0.0",
                           fc=C_BADGE_BG, ec=C_BADGE_EC, lw=1.0, zorder=3)
    ax.add_patch(badge)
    ax.text(lx + label_w / 2, ly + label_h / 2, label, ha="center", va="center",
            fontsize=fs, fontweight="bold", color="#1E3A5F", zorder=4)


def draw_node(ax, x, y, w, h, text, fs=8.2, bold=False, fc=C_NODE_BG, ec=C_NODE_EC, lw=1.15, z=3):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0.0",
                          fc=fc, ec=ec, lw=lw, zorder=z)
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", color=C_TXT,
            linespacing=1.28, zorder=z + 1)


def draw_diamond(ax, cx, cy, rx, ry, text, fs=8.4):
    pts = [(cx, cy + ry), (cx + rx, cy), (cx, cy - ry), (cx - rx, cy)]
    poly = Polygon(pts, closed=True, fc=C_NODE_BG, ec=C_NODE_EC, lw=1.2, zorder=3)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=C_TXT, zorder=4)


def draw_pill(ax, cx, cy, w, h, text, ok=True, fs=7.2):
    fc = C_OK_BG if ok else C_FAIL_BG
    ec = C_OK_EC if ok else C_FAIL_EC
    rect = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="square,pad=0.0",
                          fc=fc, ec=ec, lw=0.95, zorder=6)
    ax.add_patch(rect)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=C_TXT, zorder=7)


def draw_arrow(ax, x1, y1, x2, y2, rad=0.0, lw=1.2, color=C_ARR, z=5):
    ar = FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                         arrowstyle="-|>,head_length=5.5,head_width=3.6",
                         color=color, lw=lw, zorder=z)
    ax.add_patch(ar)


# ---------------------------------------------------------------------------
# 3. Template utama vertikal (dipakai 5 model tunggal & disesuaikan untuk EXP_300)
# ---------------------------------------------------------------------------
def gambar_satu_eksperimen(cfg: Dict, met: Dict[str, Dict[str, float]], out_png: Path) -> None:
    is_ens = cfg["key"] == "EXP_300"
    W = 11.4
    H = 27.6 if is_ens else 26.2
    fig, ax = plt.subplots(figsize=(W, H), dpi=300)
    ax.set_xlim(-0.55, W + 0.65)
    ax.set_ylim(-0.45, H)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Judul paling atas
    ax.text(W / 2, H - 0.42, cfg["judul"], ha="center", va="center",
            fontsize=12.6, fontweight="bold", color="#111827")
    ax.text(W / 2, H - 0.78, cfg["subjudul"], ha="center", va="center",
            fontsize=8.6, color="#4B5563")

    y_top = H - 1.15

    # ================= FASE 1: INGEST DATA =================
    g1_h = 1.85
    g1_y = y_top - g1_h
    draw_group(ax, 0.35, g1_y, W - 0.70, g1_h, "INGEST DATA", label_pos="top_center", label_w=2.3, label_h=0.38)

    sources = cfg["sources"]
    n_src = len(sources)
    gap_s = 0.28
    avail_w = (W - 0.70) - 0.50 - gap_s * (n_src - 1)
    sw = avail_w / n_src
    src_centers = []
    for i, s_txt in enumerate(sources):
        sx = 0.60 + i * (sw + gap_s)
        draw_node(ax, sx, g1_y + 0.22, sw, 1.05, s_txt, fs=7.8)
        src_centers.append(sx + sw / 2)

    # ================= FASE 2: QC | HUJAN AREAL | ATRIBUT/ERA5 =================
    g2_h = 3.55
    g2_y = g1_y - 0.38 - g2_h

    # Grup kiri: QC & PEMBERSIHAN
    draw_group(ax, 0.35, g2_y, 3.15, g2_h, "QC &\nPEMBERSIHAN", label_pos="top_left", label_w=1.55, label_h=0.52, fs=7.8)
    draw_node(ax, 0.55, g2_y + 2.15, 2.75, 0.72, "Reindex kalender penuh\n2013–2022 (2014 kosong)", fs=7.5)
    draw_node(ax, 0.55, g2_y + 1.18, 2.75, 0.72, "Target Q(t+1..3) TIDAK\ndiimputasi (baris NaN dibuang)", fs=7.5)
    draw_node(ax, 0.55, g2_y + 0.20, 2.75, 0.72, "Fitur: ffill kausal ≤ 2 hari\n(dilarang bfill / 2 arah)", fs=7.5)
    draw_arrow(ax, 1.92, g2_y + 2.15, 1.92, g2_y + 1.90)
    draw_arrow(ax, 1.92, g2_y + 1.18, 1.92, g2_y + 0.92)

    # Grup tengah: HUJAN AREAL DAS
    draw_group(ax, 3.80, g2_y, 3.25, g2_h, "HUJAN AREAL\nDAS CITARUM", label_pos="top_left", label_w=1.65, label_h=0.52, fs=7.8)
    draw_node(ax, 4.00, g2_y + 1.95, 2.85, 0.90, "Agregasi IMERG 30 mnt\n72 sel → 29 sel aktif DAS\nberbobot luas irisan poligon", fs=7.5)
    draw_node(ax, 4.00, g2_y + 0.45, 2.85, 1.05, "2 Jendela Jam Terbit:\nA: 18.00 t-1..18.00 t (Utama)\nB: 07.00 t..07.00 t+1 (Nowcast)", fs=7.4)
    draw_arrow(ax, 5.42, g2_y + 1.95, 5.42, g2_y + 1.50)

    # Grup kanan: ATRIBUT DAS & ERA5-LAND
    draw_group(ax, 7.35, g2_y, 3.50, g2_h, cfg["g2_right_title"], label_pos="top_center", label_w=2.30, label_h=0.42, fs=7.8)
    draw_node(ax, 7.55, g2_y + 1.95, 3.10, 0.92, cfg["g2_right_top"], fs=7.5)
    draw_node(ax, 7.55, g2_y + 0.45, 3.10, 1.05, cfg["g2_right_bot"], fs=7.5)
    draw_arrow(ax, 9.10, g2_y + 1.95, 9.10, g2_y + 1.50)

    # Panah dari Ingest Data ke 3 grup Fase 2
    draw_arrow(ax, src_centers[0], g1_y + 0.22, 1.92, g2_y + 2.87, rad=0.06)
    draw_arrow(ax, src_centers[1], g1_y + 0.22, 5.42, g2_y + 2.85, rad=-0.04)
    draw_arrow(ax, src_centers[-1], g1_y + 0.22, 9.10, g2_y + 2.87, rad=-0.06)
    if n_src >= 3:
        draw_arrow(ax, src_centers[2], g1_y + 0.22, 8.35, g2_y + 2.87, rad=-0.08)

    # ================= FASE 3: FITUR & PEMBAGIAN DATA =================
    f3_y = g2_y - 2.35
    draw_node(ax, 5.65, f3_y + 0.45, 4.35, 1.55, cfg["fitur_box"], fs=7.8)
    # Badge biru di atas kotak Fitur & Pembagian Data (persis referensi)
    b_f3 = FancyBboxPatch((6.35, f3_y + 1.82), 2.95, 0.36, boxstyle="square,pad=0.0",
                          fc=C_BADGE_BG, ec=C_BADGE_EC, lw=1.0, zorder=4)
    ax.add_patch(b_f3)
    ax.text(6.35 + 2.95 / 2, f3_y + 1.82 + 0.18, "FITUR & PEMBAGIAN DATA", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#1E3A5F", zorder=5)

    # Panah masuk ke Fitur & Pembagian Data
    draw_arrow(ax, 1.92, g2_y + 0.20, 5.65, f3_y + 1.25, rad=0.18)
    draw_arrow(ax, 5.42, g2_y + 0.45, 6.80, f3_y + 2.00, rad=0.10)
    draw_arrow(ax, 9.10, g2_y + 0.45, 8.70, f3_y + 2.00, rad=-0.08)

    # Diamond Split + Kotak Target di kiri + 2 cabang Split
    sp_cy = f3_y - 0.65
    draw_node(ax, 1.85, sp_cy - 0.38, 2.45, 0.76, cfg["target_box"], fs=7.7)
    draw_diamond(ax, 5.45, sp_cy, 0.75, 0.52, "Split", fs=8.3)
    draw_arrow(ax, 4.30, sp_cy, 4.70, sp_cy)
    draw_arrow(ax, 7.82, f3_y + 0.45, 6.20, sp_cy, rad=-0.22)

    # Dua kotak hasil Split (Temporal 4-Fold Nested CV & Dua Skenario)
    sp_box_y = sp_cy - 1.55
    draw_node(ax, 2.00, sp_box_y, 3.05, 0.88,
              "Temporal 4-Fold Rolling-Origin\nValidasi luar: 2017-10..2021-09\n(n = 1.441 hari, gap = 3 hari)", fs=7.5)
    draw_node(ax, 6.25, sp_box_y, 3.25, 0.88,
              "Inner Nested CV (82/18 + gap 3h)\nStandardScaler & seleksi HP\nhanya di dalam fold latih", fs=7.5)
    draw_arrow(ax, 4.95, sp_cy - 0.28, 3.52, sp_box_y + 0.88, rad=0.15)
    draw_arrow(ax, 5.95, sp_cy - 0.28, 7.87, sp_box_y + 0.88, rad=-0.15)

    # ================= FASE 4: PEMODELAN =================
    g4_h = 6.35 if is_ens else 4.95
    g4_y = sp_box_y - 0.42 - g4_h
    draw_group(ax, 0.35, g4_y, W - 0.70, g4_h, "Pemodelan", label_pos="top_left", label_w=1.75, label_h=0.40, fs=8.5)

    if is_ens:
        # 5 Model Anggota Sejajar di baris atas Pemodelan
        m_items = [
            "Model #1\nMLP FS4 v2\n(EXP_39v2)\n5-seed, log_rasio\nw1 = 0,420",
            "Model #2\nCatBoost FS2\n(EXP_96)\ndepth=4, log_Q\nw2 = 0,572",
            "Model #3\nMLP FS2\n(EXP_98)\n5-seed, log_rasio\nw3 = 0,000",
            "Model #4\nKratzert LSTM\n(EXP_294)\n3-seed 3D, log_r\nw4 = 0,009",
            "Model #5\nXGB Optuna\n(EXP_298)\nMono+1, log_Q\nw5 = 0,000",
        ]
        mw = 1.88
        mgap = 0.16
        mx0 = 0.58
        my_top = g4_y + g4_h - 2.05
        m_centers = []
        for idx, mt in enumerate(m_items):
            mx = mx0 + idx * (mw + mgap)
            draw_node(ax, mx, my_top, mw, 1.40, mt, fs=7.3)
            m_centers.append(mx + mw / 2)
            # Panah dari Split
            if idx < 3:
                draw_arrow(ax, 3.52, sp_box_y, mx + mw / 2, my_top + 1.40, rad=0.06)
            else:
                draw_arrow(ax, 7.87, sp_box_y, mx + mw / 2, my_top + 1.40, rad=-0.06)

        # Diamond Skenario di tengah
        dm_y = my_top - 0.92
        draw_diamond(ax, W / 2, dm_y, 0.95, 0.50, "Skenario", fs=8.2)
        for mc in m_centers:
            draw_arrow(ax, mc, my_top, W / 2, dm_y + 0.50, rad=0.0)

        # Cabang Skenario A & B
        ab_y = dm_y - 1.38
        draw_node(ax, 1.25, ab_y, 3.65, 0.88,
                  "Skenario A (Prakiraan Murni, 18.00 WIB t)\nSeleksi Top-5 nested (Fold 2–4) +\nFit NNLS (w_i ≥ 0, Σw_i = 1)", fs=7.5)
        draw_node(ax, 6.30, ab_y, 3.65, 0.88,
                  "Skenario B (Nowcast, 07.00 WIB t+1)\nSeleksi Top-5 nested (Fold 2–4) +\nFit NNLS (w_i ≥ 0, Σw_i = 1)", fs=7.5)
        draw_arrow(ax, W / 2 - 0.80, dm_y - 0.12, 3.07, ab_y + 0.88, rad=0.18)
        draw_arrow(ax, W / 2 + 0.80, dm_y - 0.12, 8.12, ab_y + 0.88, rad=-0.18)

        # Kotak gabungan bawah: Penggabungan NNLS + Conformal
        bot_m_y = g4_y + 0.28
        draw_node(ax, 2.70, bot_m_y, 5.80, 0.92,
                  "Prediksi Gabungan Q_ens = Σ w_i · Q_i  (Fold 1: rata-rata 10 kandidat)\n+ Kalibrasi Interval Conformal Kausal (kuantil residual 80% & 90%)",
                  fs=7.7, bold=True)
        draw_arrow(ax, 3.07, ab_y, 4.70, bot_m_y + 0.92, rad=0.10)
        draw_arrow(ax, 8.12, ab_y, 6.50, bot_m_y + 0.92, rad=-0.10)
        mod_out_x = [W / 2]
        mod_out_y = bot_m_y
    else:
        # Layout Pemodelan untuk 1 model spesifik (kiri: pembanding baseline, kanan: arsitektur utama + cabang Skenario A/B)
        # Kotak kiri: Baseline Pembanding
        draw_node(ax, 0.65, g4_y + 0.45, 2.70, 1.05,
                  "Pembanding Resmi:\nPersistence (NSE 0,7216)\n& Ridge FS3 (NSE 0,8391)", fs=7.5)
        draw_arrow(ax, 3.52, sp_box_y, 2.00, g4_y + 1.50, rad=0.12)

        # Kotak kanan-atas: Arsitektur Model
        arch_y = g4_y + g4_h - 1.58
        draw_node(ax, 4.30, arch_y, 6.10, 1.08, cfg["model_arch"], fs=7.8, bold=True)
        draw_arrow(ax, 3.52, sp_box_y, 6.10, arch_y + 1.08, rad=-0.08)
        draw_arrow(ax, 7.87, sp_box_y, 7.87, arch_y + 1.08, rad=0.0)

        # Diamond Skenario
        dm_y = arch_y - 0.78
        draw_diamond(ax, 7.35, dm_y, 0.88, 0.44, "Skenario", fs=8.0)
        draw_arrow(ax, 7.35, arch_y, 7.35, dm_y + 0.44)

        # Cabang Skenario A & B
        ab_y = dm_y - 1.18
        draw_node(ax, 4.10, ab_y, 2.95, 0.78, "Skenario A (18.00 WIB t)\nPrakiraan murni (0 bocor)", fs=7.5)
        draw_node(ax, 7.65, ab_y, 2.95, 0.78, "Skenario B (07.00 WIB t+1)\nNowcast (1/3 target ada)", fs=7.5)
        draw_arrow(ax, 6.65, dm_y - 0.10, 5.57, ab_y + 0.78, rad=0.15)
        draw_arrow(ax, 8.05, dm_y - 0.10, 9.12, ab_y + 0.78, rad=-0.15)

        # Transformasi balik ke m3/s
        bot_m_y = g4_y + 0.30
        draw_node(ax, 4.60, bot_m_y, 5.50, 0.80, cfg["model_post"], fs=7.6)
        draw_arrow(ax, 5.57, ab_y, 6.60, bot_m_y + 0.80, rad=0.10)
        draw_arrow(ax, 9.12, ab_y, 8.10, bot_m_y + 0.80, rad=-0.10)
        mod_out_x = [2.00, 7.35]
        mod_out_y = bot_m_y

    # ================= FASE 5: EVALUASI =================
    g5_h = 4.65
    g5_y = g4_y - 0.40 - g5_h
    draw_group(ax, 0.35, g5_y, W - 0.70, g5_h, "Evaluasi", label_pos="top_left", label_w=1.65, label_h=0.40, fs=8.5)

    mA, mB = met["A"], met["B"]
    ev1_y = g5_y + 3.40
    draw_node(ax, 3.45, ev1_y, 4.30, 0.88,
              f"Metrik Global (h = 1 hari, n = {mA['n']} hari):\n"
              f"NSE OOF, Rata-rata 4-Fold (ddof=1), KGE, PBIAS", fs=7.7)
    if is_ens:
        draw_arrow(ax, W / 2, mod_out_y, W / 2, ev1_y + 0.88)
    else:
        draw_arrow(ax, 2.00, g4_y + 0.45, 3.45, ev1_y + 0.44, rad=0.18)
        draw_arrow(ax, 7.35, mod_out_y, 6.20, ev1_y + 0.88, rad=-0.10)

    ev2_y = g5_y + 2.22
    draw_node(ax, 3.45, ev2_y, 4.30, 0.82,
              f"Metrik Debit Puncak (Q ≥ P90 latih):\n"
              f"RMSE_P90 (A: {mA['rmse_p90']:.2f} m³/s | B: {mB['rmse_p90']:.2f} m³/s)", fs=7.6)
    draw_arrow(ax, W / 2, ev1_y, W / 2, ev2_y + 0.82)

    ev3_y = g5_y + 1.08
    draw_node(ax, 3.45, ev3_y, 4.30, 0.82,
              "Uji Anti-Kebocoran (3 tanggal potong):\n"
              "Acak data > jam terbit → Δprediksi = 0,000000", fs=7.6)
    draw_arrow(ax, W / 2, ev2_y, W / 2, ev3_y + 0.82)

    ev4_y = g5_y + 0.25
    draw_node(ax, 7.65, ev4_y, 2.95, 0.96, cfg["eval_right"], fs=7.3)
    # Panah dari ev3 bawah ke ev4 kiri
    draw_arrow(ax, 5.60, ev3_y, 7.65, ev4_y + 0.48, rad=0.16)

    # Jalur balik kanan "Belum lolos" ke Fitur & Pembagian Data (persis gaya gambar referensi!)
    draw_arrow(ax, 10.60, ev4_y + 0.48, 10.00, f3_y + 1.25, rad=0.10, lw=1.0, color="#6B7280")
    draw_pill(ax, 11.05, g4_y + 0.55, 1.05, 0.28, "Belum lolos", ok=False, fs=6.8)

    # ================= FASE 6: HASIL AKHIR & OUTPUT =================
    g6_h = 3.70
    g6_y = g5_y - 0.48 - g6_h
    draw_group(ax, 0.35, g6_y, W - 0.70, g6_h, "HASIL AKHIR &\nREKAMAN OUTPUT", label_pos="top_left", label_w=2.05, label_h=0.52, fs=7.8)

    # Panah Lulus baseline dari ev4 ke Hasil Akhir
    res1_y = g6_y + 2.38
    draw_arrow(ax, 9.12, ev4_y, 9.12, res1_y + 0.98, lw=1.35)
    draw_pill(ax, 9.12, g5_y - 0.16, 1.48, 0.28, "Lulus baseline", ok=True, fs=7.0)

    # Kotak hasil Skenario A & B di kanan atas
    draw_node(ax, 5.15, res1_y, 5.45, 0.98,
              f"Skenario A (Utama): NSE OOF = {mA['nse_oof']:.4f} | 4-Fold = {mA['f_mean']:.4f} ± {mA['f_sd']:.4f}\n"
              f"KGE = {mA['kge']:.4f} | PBIAS = {mA['pbias']:+.2f}% | RMSE_P90 = {mA['rmse_p90']:.2f} m³/s",
              fs=7.5, bold=True, fc="#EDF7ED", ec="#2E7D32")

    res2_y = g6_y + 1.22
    draw_node(ax, 5.15, res2_y, 5.45, 0.90,
              f"Skenario B (Nowcast): NSE OOF = {mB['nse_oof']:.4f} | 4-Fold = {mB['f_mean']:.4f} ± {mB['f_sd']:.4f}\n"
              f"KGE = {mB['kge']:.4f} | PBIAS = {mB['pbias']:+.2f}% | RMSE_P90 = {mB['rmse_p90']:.2f} m³/s",
              fs=7.5)
    draw_arrow(ax, 7.87, res1_y, 7.87, res2_y + 0.90)

    # Kotak kiri: Artefak & Grafik
    draw_node(ax, 0.65, g6_y + 1.22, 3.85, 0.95, cfg["out_left"], fs=7.4)
    draw_arrow(ax, 5.15, res2_y + 0.45, 4.50, g6_y + 1.70, rad=0.06)

    # Kotak bawah: Status & Catatan Ilmiah
    draw_node(ax, 1.65, g6_y + 0.20, 7.90, 0.78, cfg["footer_box"], fs=7.25)
    draw_arrow(ax, 7.87, res2_y, 6.80, g6_y + 0.98, rad=-0.08)
    draw_arrow(ax, 2.57, g6_y + 1.22, 3.60, g6_y + 0.98, rad=0.08)

    # Jalur balik kiri dari bawah ke QC/Ingest (audit & holdout 2023-2025)
    draw_arrow(ax, 1.65, g6_y + 0.58, 0.55, g2_y + 2.50, rad=-0.08, lw=0.95, color="#6B7280")

    plt.tight_layout(pad=0.25)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    shutil.copy2(out_png, ART_DIR / out_png.name)
    print(f"[OK] {out_png.name}  (A OOF={mA['nse_oof']:.4f}, B OOF={mB['nse_oof']:.4f})")


def main() -> None:
    metrik = muat_semua_metrik()

    daftar_cfg: List[Dict] = [
        {
            "key": "EXP_300",
            "fname": "01_alur_EXP_part300_EnsBesar_NNLS.png",
            "judul": "ALUR PIPELINE EXP_part300_EnsBesar_NNLS (ENSEMBLE NNLS 5 MODEL)",
            "subjudul": "PDA Citarum-Nanjung | Penggabungan Top-5 Nested dari 10 Kandidat Lintas Keluarga + Interval Conformal (h = 1 hari)",
            "sources": [
                "Debit PDA BWS\nNanjung (07/12/18)\n2013 & 2015–2022",
                "Hujan Satelit\nIMERG V07B 30 mnt\nGrid 8×9 (72 sel)",
                "DEM SRTM 30 m\nPoligon DAS Hulu\n1.746,10 km²",
                "ERA5-Land v2\nswvl1..3, ET, PET\n(khusus EXP_39v2)",
            ],
            "g2_right_title": "ATRIBUT DAS & ERA5-LAND",
            "g2_right_top": "Poligon DAS SRTM 30 m (+1,64% vs\n1.718 km²) → bobot spasial 3 zona\n(hulu, tengah, hilir) & 10 fitur spasial",
            "g2_right_bot": "ERA5-Land v2 berbobot poligon DAS\n(akumulasi benar, tanpa t2m, shift 0)\ndipakai oleh anggota Model #1 (FS4 v2)",
            "fitur_box": "Gabungan 3 Set Fitur Kausal:\n• FS2 (45 fitur): Q/P lag 0–6, API, roll, musim, spasial\n• FS3 (52 fitur): FS2 + 7 antekeden/resesi\n• FS4 v2 (50 fitur): FS2 + 5 ERA5-Land v2",
            "target_box": "Target: Q(t+1)\n(log_Q & log_rasio\n→ balik ke m³/s)",
            "eval_right": "Interval Conformal 90%:\nA: cakupan 90,24% (70,45 m³/s)\nB: cakupan 90,15% (63,04 m³/s)\nΔNSE vs MLP FS4: +0,0018 (t.s.)",
            "out_left": "Paket Beku Holdout:\nresults/beku_holdout/\n(bobot, skrip, SHA-256)\nSiap Blok 8 jika 2023–2025 ada",
            "footer_box": "Catatan Ilmiah: Hindcast (IMERG Final Run V07B), terseleksi dari >190 kandidat CV tanpa holdout bersih 2023–2025.\nSkenario B = nowcast (07.00 WIB t+1). Target NSE 0,90 tidak tercapai (batas informasi data harian 1 pos).",
        },
        {
            "key": "EXP_39v2",
            "fname": "02_alur_EXP_part39_v2_MLP_FS4.png",
            "judul": "ALUR PIPELINE EXP_part39_v2 (MLP FS4 v2 5-SEED + ERA5-LAND v2)",
            "subjudul": "PDA Citarum-Nanjung | Model Anggota #1 pada Ensemble NNLS (Bobot Fold 4 A: w1 = 0,420) | h = 1 hari",
            "sources": [
                "Debit PDA BWS\nNanjung (07/12/18)\n2013 & 2015–2022",
                "Hujan Satelit\nIMERG V07B 30 mnt\nGrid 8×9 (72 sel)",
                "DEM SRTM 30 m\nPoligon DAS Hulu\n1.746,10 km²",
                "ERA5-Land v2\nswvl1..3, ET, PET\n(perbaikan akumulasi)",
            ],
            "g2_right_title": "ERA5-LAND v2 BERBOBOT DAS",
            "g2_right_top": "Konversi akumulasi jam-jaman UTC→WIB\n(selisih langkah + cek 3 tanggal uji)\nHapus era5_t2m; hanya swvl1..3, ET, PET",
            "g2_right_bot": "Rata-rata berbobot poligon DAS SRTM 30 m\nPenyelarasan kausal shift(0) untuk\nSkenario A (18.00) & Skenario B (07.00)",
            "fitur_box": "Set Fitur FS4 v2 (50 fitur kausal):\n• 32 F2 (Q/P lag 0–6, API, roll)\n• 3 fitur musim (sin/cos DOY, bulan)\n• 10 fitur spasial DAS + 5 ERA5-Land v2",
            "target_box": "Target: log_rasio\ny = ln(Q(t+1) / Q(t))\n(horizon h = 1 hari)",
            "model_arch": "Arsitektur: Multi-Layer Perceptron (MLP 2-Lapisan, PyTorch GPU)\nStandardScaler inner | Dropout + Weight Decay + Early Stopping\nMulti-seed 5 run [42, 101, 202, 303, 999] + uji reprodusibilitas 2×",
            "model_post": "Rata-rata 5 seed pada skala prediksi → transformasi balik ke m³/s:\nQ_hat(t+1) = Q(t) · exp(y_hat_mean)",
            "eval_right": "Kontribusi ERA5-Land v2:\nΔNSE vs MLP FS2 (A): +0,0030\nCI 95% melintasi nol (t.s.)\nBobot di EXP_300 F4: w1 = 0,420",
            "out_left": "Berkas Output & Hash:\noof_EXP_part39_v2_mlp_A/B_run1.csv\nReprodusibilitas 2× + SHA-256\n(EXP_37–39 lama diarsip INVALID)",
            "footer_box": "Catatan Ilmiah: Model tunggal neural terbaik di Skenario A (OOF = 0,8473) & B (OOF = 0,8842). Hindcast IMERG Final Run V07B;\nvariasi kecil antar-run GPU terdokumentasi. Tidak ada holdout bersih 2023–2025.",
        },
        {
            "key": "EXP_96",
            "fname": "03_alur_EXP_part96_CatBoost_FS2.png",
            "judul": "ALUR PIPELINE EXP_part96 (CATBOOST FS2 — GRADIENT BOOSTING)",
            "subjudul": "PDA Citarum-Nanjung | Model Anggota #2 pada Ensemble NNLS (Bobot Terbesar Fold 4 A: w2 = 0,572) | h = 1 hari",
            "sources": [
                "Debit PDA BWS\nNanjung (07/12/18)\n2013 & 2015–2022",
                "Hujan Satelit\nIMERG V07B 30 mnt\nGrid 8×9 (72 sel)",
                "DEM SRTM 30 m\nPoligon DAS Hulu\n1.746,10 km²",
            ],
            "g2_right_title": "ATRIBUT SPASIAL DAS",
            "g2_right_top": "Poligon DAS SRTM 30 m (+1,64% vs\n1.718 km² resmi) → 29 sel IMERG aktif\ndi dalam batas DAS Citarum Hulu",
            "g2_right_bot": "Agregasi 3 zona hujan DAS:\nhulu, tengah, hilir + rasio hulu/hilir\n& maks sel (tanpa fitur ERA5-Land)",
            "fitur_box": "Set Fitur FS2 (45 fitur kausal):\n• 32 F2 (Q/P lag 0–6, API, roll 3/7/14h)\n• 3 fitur musim (sin/cos DOY, bulan)\n• 10 fitur spasial DAS (hulu/tengah/hilir)",
            "target_box": "Target: log_Q\ny = ln(1 + Q(t+1))\n(horizon h = 1 hari)",
            "model_arch": "Arsitektur: CatBoostRegressor (Oblivious Decision Trees)\nHyperparameter terseleksi nested inner CV:\ndepth = 4 | iterations = 300 | learning_rate = 0,04 | loss = RMSE",
            "model_post": "Prediksi pohon simetris pada skala log_Q → transformasi balik:\nQ_hat(t+1) = max(0, exp(y_hat) − 1)  [m³/s]",
            "eval_right": "Peran di Ensemble & SHAP:\nModel tunggal OOF tertinggi (A)\nStabil di debit puncak (P90)\nBobot di EXP_300 F4: w2 = 0,572",
            "out_left": "Berkas Output & Beku:\noof_EXP_part96_catboost_FS2_A/B.csv\nTersimpan di beku_holdout/\n(model beku + SHA-256)",
            "footer_box": "Catatan Ilmiah: Model pohon terbaik (OOF A = 0,8475; 4-Fold = 0,8060 ± 0,0639) dan menjadi tulang punggung bobot NNLS (0,572).\nSkor terseleksi dari >190 kandidat CV; hindcast IMERG Final Run V07B tanpa holdout bersih 2023–2025.",
        },
        {
            "key": "EXP_98",
            "fname": "04_alur_EXP_part98_MLP_FS2.png",
            "judul": "ALUR PIPELINE EXP_part98 (MLP FS2 5-SEED — NEURAL TABULAR)",
            "subjudul": "PDA Citarum-Nanjung | Model Anggota #3 pada Ensemble NNLS (Bobot Fold 4 A: w3 = 0,000) | h = 1 hari",
            "sources": [
                "Debit PDA BWS\nNanjung (07/12/18)\n2013 & 2015–2022",
                "Hujan Satelit\nIMERG V07B 30 mnt\nGrid 8×9 (72 sel)",
                "DEM SRTM 30 m\nPoligon DAS Hulu\n1.746,10 km²",
            ],
            "g2_right_title": "ATRIBUT SPASIAL DAS",
            "g2_right_top": "Poligon DAS SRTM 30 m (+1,64% vs\n1.718 km² resmi) → 29 sel IMERG aktif\ndi dalam batas DAS Citarum Hulu",
            "g2_right_bot": "Agregasi 3 zona hujan DAS:\nhulu, tengah, hilir + gradien spasial\n(baseline neural tanpa ERA5-Land)",
            "fitur_box": "Set Fitur FS2 (45 fitur kausal):\n• 32 F2 (Q/P lag 0–6, API, roll 3/7/14h)\n• 3 fitur musim (sin/cos DOY, bulan)\n• 10 fitur spasial DAS (hulu/tengah/hilir)",
            "target_box": "Target: log_rasio\ny = ln(Q(t+1) / Q(t))\n(horizon h = 1 hari)",
            "model_arch": "Arsitektur: Multi-Layer Perceptron (MLP 2-Lapisan, PyTorch)\nStandardScaler inner split | ReLU + Dropout + Early Stopping\nEvaluasi 5 seed [42, 101, 202, 303, 999] (SD antar-seed ±0,0027)",
            "model_post": "Rata-rata prediksi 5 seed → transformasi balik ke m³/s:\nQ_hat(t+1) = Q(t) · exp(y_hat_mean)",
            "eval_right": "Perbandingan vs Model Lain:\nMengungguli TimesFM 2.5 zero-shot\n(14/14 kasus, p_holm = 0,028)\nBobot di EXP_300 F4: w3 = 0,000*",
            "out_left": "Berkas Output & Beku:\noof_EXP_part98_mlp_FS2_A/B.csv\nTersimpan di beku_holdout/\n(model beku + SHA-256)",
            "footer_box": "Catatan Ilmiah: *Pada Fold 4 EXP_300, NNLS memberi w3 = 0,000 karena sinyal MLP sudah terwakili oleh EXP_39v2 (MLP FS4 v2).\nHindcast IMERG Final Run V07B; terseleksi dari >190 kandidat CV tanpa holdout bersih 2023–2025.",
        },
        {
            "key": "EXP_294",
            "fname": "05_alur_EXP_part294_Kratzert_LSTM.png",
            "judul": "ALUR PIPELINE EXP_part294_Kratzert_LSTM (LSTM 3-SEED MULTI-HORIZON)",
            "subjudul": "PDA Citarum-Nanjung | Model Anggota #4 pada Ensemble NNLS (Bobot Fold 4 A: w4 = 0,009) | h = 1..3 hari",
            "sources": [
                "Debit PDA BWS\nNanjung (07/12/18)\n2013 & 2015–2022",
                "Hujan Satelit\nIMERG V07B 30 mnt\nGrid 8×9 (72 sel)",
                "DEM SRTM 30 m\nPoligon DAS Hulu\n1.746,10 km²",
            ],
            "g2_right_title": "SEKSI SEKUENS 3D & SPASIAL",
            "g2_right_top": "Poligon DAS SRTM 30 m (+1,64% vs\n1.718 km² resmi) → 10 fitur spasial\n(hulu, tengah, hilir, maks sel DAS)",
            "g2_right_bot": "Pembentukan tensor sekuens 3D\n(N_sampel × window 14 hari × 45 fitur)\ndipotong ketat di celah tahun (> 2 hari)",
            "fitur_box": "Set Fitur Sekuens 3D FS2 (45 fitur × 14 hari):\n• 32 F2 (Q/P lag, API, roll) + 3 musim\n• 10 fitur spasial DAS\n• StandardScaler fit strictly di inner train",
            "target_box": "Target Multi-Horizon:\nlog_rasio h+1, h+2, h+3\n(evaluasi utama h = 1)",
            "model_arch": "Arsitektur: Kratzert-style LSTM (PyTorch GPU, 3 Seed)\nSequence-to-Vector LSTM (hidden=64, 2 layer, dropout=0,2)\nAdamW + CosineAnnealing + Early Stopping (inner 82/18 + gap 3h)",
            "model_post": "Rata-rata 3 seed untuk head h+1 → transformasi balik ke m³/s:\nQ_hat(t+1) = Q(t) · exp(y_hat_mean)",
            "eval_right": "Kelebihan Sekuensial:\nSatu-satunya model rekuren (3D)\nyang masuk Top-5 Fold 4 EXP_300\nBobot di EXP_300 F4: w4 = 0,009",
            "out_left": "Berkas Output:\nresults/lanjutan/\noof_EXP_part294_Kratzert_LSTM_A/B.csv\n(tercatat di registry.csv)",
            "footer_box": "Catatan Ilmiah: Model sekuensial 3D terbaik di jalur lanjutan (OOF A = 0,8422; B = 0,8781), menambah keragaman keluarga model pada NNLS.\nHindcast IMERG Final Run V07B; terseleksi dari >190 kandidat CV tanpa holdout bersih 2023–2025.",
        },
        {
            "key": "EXP_298",
            "fname": "06_alur_EXP_part298_XGBoost_Optuna_Mono.png",
            "judul": "ALUR PIPELINE EXP_part298_XGB_Optuna_Mono (XGBOOST MONOTONIC FS3)",
            "subjudul": "PDA Citarum-Nanjung | Model Anggota #5 pada Ensemble NNLS (Bobot Fold 4 A: w5 = 0,000) | h = 1 hari",
            "sources": [
                "Debit PDA BWS\nNanjung (07/12/18)\n2013 & 2015–2022",
                "Hujan Satelit\nIMERG V07B 30 mnt\nGrid 8×9 (72 sel)",
                "DEM SRTM 30 m\nPoligon DAS Hulu\n1.746,10 km²",
            ],
            "g2_right_title": "ATRIBUT SPASIAL & ANTEKEDEN",
            "g2_right_top": "Poligon DAS SRTM 30 m (+1,64% vs\n1.718 km² resmi) → 10 fitur spasial\n(hulu, tengah, hilir, maks sel DAS)",
            "g2_right_bot": "Ekstraksi 7 fitur antekeden & resesi\n(rasio Q/Q_lag, kumulatif hujan panjang,\nindeks kebasahan) untuk kendala fisika",
            "fitur_box": "Set Fitur FS3 (52 fitur kausal):\n• 45 fitur FS2 (F2 + musim + spasial DAS)\n• + 7 fitur antekeden/resesi hidrologi\n• Penandaan indeks fitur hujan (+1 mono)",
            "target_box": "Target: log_Q\ny = ln(1 + Q(t+1))\n(horizon h = 1 hari)",
            "model_arch": "Arsitektur: XGBoostRegressor + Monotonic Constraint (+1 Hujan)\nOptimasi Hyperparameter Optuna 40 Trial (strictly nested inner CV)\nKendala fisika: tambahan hujan tidak boleh menurunkan prediksi Q",
            "model_post": "Prediksi XGBoost (konsisten fisika) → transformasi balik ke m³/s:\nQ_hat(t+1) = max(0, exp(y_hat) − 1)",
            "eval_right": "Efek Kendala Monotonik:\nMenjaga respons hujan-debit tetap\nfisis saat ekstrapolasi hujan lebat\nBobot di EXP_300 F4: w5 = 0,000*",
            "out_left": "Berkas Output:\nresults/lanjutan/\noof_EXP_part298_XGB_Optuna_Mono_A/B.csv\n(tercatat di registry.csv)",
            "footer_box": "Catatan Ilmiah: *Pada Fold 4 EXP_300, NNLS memberi w5 = 0,000 karena komponen pohon sudah didominasi CatBoost FS2 (0,572).\nHindcast IMERG Final Run V07B; terseleksi dari >190 kandidat CV tanpa holdout bersih 2023–2025.",
        },
    ]

    for cfg in daftar_cfg:
        gambar_satu_eksperimen(cfg, metrik[cfg["key"]], OUT_DIR / cfg["fname"])

    print(f"=== SEMUA 6 GAMBAR ALUR VERTIKAL SELESAI -> {OUT_DIR} ===")


if __name__ == "__main__":
    main()
