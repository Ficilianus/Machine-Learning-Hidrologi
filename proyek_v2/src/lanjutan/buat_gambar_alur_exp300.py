"""
Membuat Gambar Alur Rinci 300 dpi: Data -> Preprocessing -> 5 Model Anggota -> Ensemble NNLS -> Hasil
=====================================================================================================
Menghitung top-5 & bobot NNLS aktual langsung dari berkas OOF di disk (Fold 4, Skenario A),
lalu merender diagram alur rinci berlabel Bahasa Indonesia ke:
  `proyek_v2/results/naskah/gambar/G10_alur_lengkap_EXP_part300_NNLS.png`
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import nnls

ROOT_V2 = Path(r"D:\7. Machine Learning Hidrologi\proyek_v2")
RES = ROOT_V2 / "results"
PO, PL = RES / "pred", RES / "lanjutan" / "pred"
OUT_PNG = RES / "naskah" / "gambar" / "G10_alur_lengkap_EXP_part300_NNLS.png"
ART_PNG = Path(r"C:\Users\LEGION\.gemini\antigravity\brain\f3d7d7ed-dec4-4ebd-bdd7-98097a94f3d0\G10_alur_lengkap_EXP_part300_NNLS.png")


def get_fold4_top5_and_weights(sk: str = "A"):
    cfg = yaml.safe_load((ROOT_V2 / "config.yaml").read_text(encoding="utf-8"))
    pool = {
        "Ridge FS3 (EXP_FS3_01)": PO / f"EXP_part_FS3_01_oof_{sk}.parquet",
        "CatBoost FS2 (EXP_96)": PO / f"EXP_part96_oof_{sk}.parquet",
        "MLP FS2 5-Seed (EXP_98)": PO / f"EXP_part98_oof_{sk}.parquet",
        "MLP FS4 v2 5-Seed (EXP_39v2)": PO / f"EXP_part39_v2_FS4_oof_{sk}.parquet",
        "XGBoost Optuna Mono (EXP_298)": PL / f"EXP_part298_XGB_Optuna_Mono_oof_{sk}.parquet",
        "LightGBM Optuna Mono (EXP_297)": PL / f"EXP_part297_LGBM_Optuna_Mono_oof_{sk}.parquet",
        "Kratzert LSTM 3-Seed (EXP_294)": PL / f"EXP_part294_Kratzert_LSTM_oof_{sk}.parquet",
        "GRU 3-Seed (EXP_293)": PL / f"EXP_part293_Scratch_GRU_oof_{sk}.parquet",
        "CatBoost+TimesFM (tfm13_fix)": PL / f"EXP_tfm13_fix_CatBoost_oof_{sk}.parquet",
        "MLP+Emb TimesFM (tfm12)": PL / f"EXP_tfm12_MLP_oof_{sk}.parquet",
    }
    base = pd.read_parquet(pool["MLP FS2 5-Seed (EXP_98)"])[["tanggal", "obs_h1"]].copy()
    base["tanggal"] = pd.to_datetime(base["tanggal"])
    for k, p in pool.items():
        d = pd.read_parquet(p)[["tanggal", "pred_h1"]].rename(columns={"pred_h1": k})
        d["tanggal"] = pd.to_datetime(d["tanggal"])
        base = base.merge(d, on="tanggal")
    names = list(pool.keys())
    nse = lambda y, p: float(1.0 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2))
    # Ambil seleksi Fold 4 (dilatih pada Fold 1..3, 2017-10..2020-09)
    vs4 = pd.Timestamp(cfg["validasi"]["folds_cv"][3]["val_awal"])
    m = base["tanggal"] < vs4
    y = base.loc[m, "obs_h1"].to_numpy()
    P = base.loc[m, names].to_numpy()
    sc = sorted([(nm, nse(y, P[:, j])) for j, nm in enumerate(names)], key=lambda x: x[1], reverse=True)[:5]
    idx = [names.index(nm) for nm, _ in sc]
    w, _ = nnls(P[:, idx], y)
    w = w / np.sum(w)
    # Juga ambil NSE OOF penuh tiap anggota
    y_all = base["obs_h1"].to_numpy()
    out = []
    for (nm, s_prev), wi in zip(sc, w):
        s_full = nse(y_all, base[nm].to_numpy())
        out.append((nm, round(s_full, 4), round(float(wi), 3)))
    return out


def box(ax, x, y, w, h, title, lines, fc, ec, title_color="#FFFFFF", header_h=0.42, title_fs=9.5, body_fs=8.2):
    # Badan utama
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", fc=fc, ec=ec, lw=1.8, zorder=2)
    ax.add_patch(rect)
    # Header bar
    hdr = FancyBboxPatch((x, y + h - header_h), w, header_h, boxstyle="round,pad=0.06,rounding_size=0.12", fc=ec, ec=ec, lw=1.2, zorder=3)
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center", color=title_color, fontsize=title_fs, fontweight="bold", zorder=4)
    # Isi teks
    y_cur = y + h - header_h - 0.22
    step = (h - header_h - 0.28) / max(len(lines), 1)
    for ln in lines:
        ax.text(x + 0.16, y_cur, ln, ha="left", va="top", color="#132030", fontsize=body_fs, zorder=4)
        y_cur -= step


def arrow(ax, x1, y1, x2, y2, col="#334155", lw=1.8, rad=0.0):
    ar = FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                         arrowstyle="-|>,head_length=7,head_width=4.5", color=col, lw=lw, zorder=5)
    ax.add_patch(ar)


def main() -> None:
    top5_A = get_fold4_top5_and_weights("A")
    print("Top-5 Fold 4 Skenario A (nama, OOF_penuh, bobot_NNLS):", top5_A)

    fig, ax = plt.subplots(figsize=(20, 11.2), dpi=300)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 11.2)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    # Banner Judul
    ax.text(10.0, 10.85, "ALUR LENGKAP PIPELINE ENSEMBLE NNLS (EXP_part300_EnsBesar_NNLS) — PDA CITARUM-NANJUNG",
            ha="center", va="center", fontsize=15.5, fontweight="bold", color="#132030")
    ax.text(10.0, 10.48, "Dari Data Mentah → Preprocessing Anti-Kebocoran → 5 Model Anggota Terpilih (Nested) → Penggabungan NNLS & Conformal → Hasil Akhir (h = 1 hari)",
            ha="center", va="center", fontsize=10.5, color="#475569")

    # Warna tahap
    C_DATA, B_DATA = "#E3EFFB", "#1D5FA7"
    C_PREP, B_PREP = "#E0F4F1", "#0F7E73"
    C_MOD,  B_MOD  = "#FDF0E4", "#C85D11"
    C_ENS,  B_ENS  = "#F0E8FB", "#6A3AB2"
    C_RES,  B_RES  = "#EDF7ED", "#1E7E34"

    # === KOLOM 1: TAHAP 1 — DATA MENTAH (x = 0.3..3.8) ===
    ax.text(2.05, 10.05, "1. TAHAP DATA", ha="center", va="center", fontsize=11.5, fontweight="bold", color=B_DATA)
    box(ax, 0.35, 7.25, 3.4, 2.55, "Debit PDA BWS Nanjung", [
        "• Pos 02-016-04-02 (-6,942°; 107,536°)",
        "• Luas DAS SRTM 30 m: 1.746,10 km²",
        "  (+1,64% vs 1.718 km² resmi)",
        "• Harian = rata-rata bacaan",
        "  07.00, 12.00, 18.00 WIB hari t",
        "• Seri: 2013 & 2015–2022 (2014 kosong)",
    ], C_DATA, B_DATA)

    box(ax, 0.35, 4.25, 3.4, 2.70, "Hujan IMERG V07B & ERA5-Land", [
        "• IMERG Final Run V07B (30 menit, 0,1°)",
        "• Grid 8×9 = 72 sel (29 sel aktif DAS)",
        "• Rata-rata berbobot luas irisan DAS",
        "  (r = 0,9999 vs gpm_mm; 3.652 hari, 0 NaN)",
        "• ERA5-Land v2 (swvl1..3, ET, PET)",
        "  berbobot poligon DAS (khusus FS4 v2)",
    ], C_DATA, B_DATA)

    box(ax, 0.35, 1.35, 3.4, 2.60, "Dua Skenario Jam Terbit", [
        "• Skenario A (UTAMA — Prakiraan Murni):",
        "  Hujan 18.00 t-1..18.00 t",
        "  Terbit: 18.00 WIB hari t (0 kebocoran)",
        "• Skenario B (NOWCAST):",
        "  Hujan 07.00 t..07.00 t+1",
        "  Terbit: 07.00 WIB t+1 (1/3 target ada)",
    ], "#FCEAEA", "#B8292F")

    # === KOLOM 2: TAHAP 2 — PREPROCESSING & VALIDASI (x = 4.35..8.05) ===
    ax.text(6.20, 10.05, "2. TAHAP PREPROCESSING & CV", ha="center", va="center", fontsize=11.5, fontweight="bold", color=B_PREP)
    box(ax, 4.35, 6.75, 3.7, 3.05, "Pembersihan Anti-Kebocoran", [
        "1. Reindex kalender penuh 2013–2022",
        "2. Target Q(t+1..3) TIDAK diimputasi",
        "   (baris target NaN langsung dibuang)",
        "3. Fitur: ffill kausal ≤ 2 hari saja",
        "   (dilarang bfill / interpolasi 2 arah)",
        "4. Uji kebocoran 3 tanggal potong:",
        "   acak data > t → selisih prediksi = 0",
    ], C_PREP, B_PREP)

    box(ax, 4.35, 3.75, 3.7, 2.75, "Rekayasa Fitur & Transformasi", [
        "• FS2 (45 fitur): 32 F2 (Q/P lag 0–6,",
        "  API, roll) + 3 musim + 10 spasial DAS",
        "• FS3 (52 fitur): FS2 + 7 antekeden/resesi",
        "• FS4 v2 (50 fitur): FS2 + 5 ERA5-Land v2",
        "• Target: log_Q = ln(1+Q) &",
        "  log_rasio = ln(Q(t+1)/Q(t)) → m³/s",
    ], C_PREP, B_PREP)

    box(ax, 4.35, 1.35, 3.7, 2.15, "4-Fold Rolling-Origin Nested CV", [
        "• Validasi luar: 2017-10..2021-09",
        "  (4 fold, gap = 3 hari, n = 1.441 hari)",
        "• Seleksi HP & StandardScaler strictly",
        "  di dalam inner split 82/18 (+ gap 3h)",
    ], C_PREP, B_PREP)

    # Panah Data -> Preprocessing
    arrow(ax, 3.80, 8.40, 4.30, 8.40, B_DATA)
    arrow(ax, 3.80, 5.50, 4.30, 5.50, B_DATA)
    arrow(ax, 3.80, 2.50, 4.30, 2.50, "#B8292F")

    # === KOLOM 3: TAHAP 3 — 5 MODEL ANGGOTA TERPILIH (x = 8.65..13.25) ===
    ax.text(10.95, 10.12, "3. LIMA MODEL ANGGOTA TERPILIH (NESTED)", ha="center", va="center", fontsize=11.0, fontweight="bold", color=B_MOD)
    ax.text(10.95, 9.72, "Top-5 dari 10 kandidat lintas keluarga\n(seleksi fold sebelumnya; contoh Fold 4 A)",
            ha="center", va="center", fontsize=7.6, color="#7C2D12", style="italic")

    # Detail deskripsi singkat tiap model di top5_A
    desc_map = {
        "CatBoost FS2 (EXP_96)": "Pohon oblivious depth=4, iter=300, lr=0,04 | FS2, log_Q",
        "MLP FS4 v2 5-Seed (EXP_39v2)": "Neural 2-lapisan 5-seed + ERA5-Land v2 | FS4 v2, log_rasio",
        "MLP FS2 5-Seed (EXP_98)": "Neural 2-lapisan 5-seed [42..999] | FS2, log_rasio",
        "XGBoost Optuna Mono (EXP_298)": "Optuna 40 trial nested + monotonic hujan (+1) | FS3, log_Q",
        "LightGBM Optuna Mono (EXP_297)": "Optuna 40 trial nested + monotonic hujan (+1) | FS3, log_rasio",
        "Ridge FS3 (EXP_FS3_01)": "Regresi linear L2 alpha=200, deterministik | FS3, log_rasio",
        "Kratzert LSTM 3-Seed (EXP_294)": "LSTM multi-horizon h+1..h+3 (3-seed) | FS2 3D, log_rasio",
        "CatBoost+TimesFM (tfm13_fix)": "Stacking T01 zero-shot penuh + FS2 | log_Q",
        "MLP+Emb TimesFM (tfm12)": "FS2 + PCA-16 Embedding TimesFM 2.5 | 5-seed, log_rasio",
    }

    y_starts = [7.98, 6.32, 4.66, 3.00, 1.34]
    for idx_m, ((nm, s_oof, wi), ym) in enumerate(zip(top5_A, y_starts), 1):
        desc = desc_map.get(nm, "Model terseleksi nested CV")
        box(ax, 8.65, ym, 4.60, 1.36, f"Model #{idx_m}: {nm}", [
            f"• {desc}",
            f"• NSE OOF (A): {s_oof:.4f}  |  Bobot NNLS F4: w{idx_m} = {wi:.3f}",
        ], C_MOD, B_MOD, header_h=0.38, title_fs=8.6, body_fs=7.6)
        # Panah dari Preprocessing ke tiap model
        arrow(ax, 8.10, 5.15, 8.60, ym + 0.68, B_PREP, lw=1.4)
        # Panah dari tiap model ke Ensemble NNLS
        arrow(ax, 13.30, ym + 0.68, 13.95, 6.75, B_MOD, lw=1.6)

    # === KOLOM 4: TAHAP 4 — ENSEMBLE NNLS & HASIL AKHIR (x = 14.0..19.65) ===
    ax.text(16.82, 10.05, "4. ENSEMBLE NNLS & HASIL AKHIR", ha="center", va="center", fontsize=11.5, fontweight="bold", color=B_ENS)

    box(ax, 14.0, 5.55, 5.65, 4.20, "Penggabungan Ensemble NNLS + Conformal", [
        "• Metode: Non-Negative Least Squares (NNLS)",
        "  Q_ens = w1·Q1 + w2·Q2 + w3·Q3 + w4·Q4 + w5·Q5",
        "  dengan syarat w_i ≥ 0 dan Σ w_i = 1",
        "• Strictly Nested Rolling-Origin:",
        "  - Fold 1: rata-rata 10 kandidat (0 bocor)",
        "  - Fold 2..4: pilih Top-5 & fit w_i hanya dari",
        "    fold validasi sebelumnya",
        "• Kalibrasi Interval Conformal Kausal (Fold 2–4):",
        "  kuantil residual |Q_obs − Q_ens| 80% & 90%",
    ], C_ENS, B_ENS)

    arrow(ax, 16.82, 5.50, 16.82, 4.98, B_ENS, lw=2.2)

    box(ax, 14.0, 1.35, 5.65, 3.55, "Hasil Akhir EXP_part300_EnsBesar_NNLS (h = 1)", [
        "SKENARIO A (Prakiraan Murni, 18.00 WIB t):",
        "  • NSE OOF = 0,8491  |  4-Fold (ddof=1) = 0,8073 ± 0,0732",
        "  • KGE = 0,8604 | PBIAS = -2,83% | RMSE_P90 = 54,52 m³/s",
        "  • Conformal 90%: cakupan 90,24% (lebar 70,45 m³/s)",
        "SKENARIO B (NOWCAST, 07.00 WIB t+1):",
        "  • NSE OOF = 0,8856  |  4-Fold (ddof=1) = 0,8570 ± 0,0466",
        "  • KGE = 0,8900 | PBIAS = -1,88% | RMSE_P90 = 44,95 m³/s",
        "  • Conformal 90%: cakupan 90,15% (lebar 63,04 m³/s)",
    ], C_RES, B_RES)

    # Footer Kejujuran Ilmiah
    ax.text(10.0, 0.55,
            "Catatan Ilmiah: Hindcast (IMERG Final Run V07B), bukan operasional real-time. Skor CV terseleksi dari >190 kandidat; tanpa holdout bersih 2023–2025. "
            "Selisih Ensemble NNLS terhadap MLP FS4 v2 (+0,0018, CI 95% [-0,0026, +0,0074]) tidak signifikan secara statistik. Target NSE 0,90 belum tercapai (batas informasi data).",
            ha="center", va="center", fontsize=8.3, color="#475569", style="italic")

    plt.tight_layout(pad=0.3)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(OUT_PNG, ART_PNG)
    print(f"=== GAMBAR ALUR EXP_part300 SELESAI -> {OUT_PNG} ===")


if __name__ == "__main__":
    main()
