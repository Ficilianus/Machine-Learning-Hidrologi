"""
buat_gambar_seasonal.py
=======================
Membuat 4 gambar PNG 300 dpi (berlabel Bahasa Indonesia, satuan jelas, legenda
tidak menimpa grafik) di `proyek_v2/results/seasonal/gambar/`:
  1. S01_skill_vs_horizon_1_12.png
  2. S02_perbandingan_model_dan_musim.png
  3. S03_prakiraan_vs_observasi_bulanan.png
  4. S04_tercile_heatmap_dan_tahun_ekstrem.png
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_V2 = Path(r"D:\7. Machine Learning Hidrologi\proyek_v2")
OUT_SEAS = ROOT_V2 / "results" / "seasonal"
DIR_TAB = OUT_SEAS / "tabel"
DIR_PRED = OUT_SEAS / "pred"
DIR_IMG = OUT_SEAS / "gambar"
ART_DIR = Path(r"C:\Users\LEGION\.gemini\antigravity\brain\f3d7d7ed-dec4-4ebd-bdd7-98097a94f3d0")
DIR_IMG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def main() -> None:
    df_u = pd.read_csv(DIR_TAB / "T01_hasil_utama_3bulan_rolling.csv")
    df_k = pd.read_csv(DIR_TAB / "T04_kurva_skill_horizon_1_12.csv")
    df_a = pd.read_csv(DIR_TAB / "T05_ablasi_das_vs_enso_iod.csv")
    df_m = pd.read_csv(DIR_TAB / "T06_hasil_per_musim_hujan_kemarau.csv")
    df_e = pd.read_csv(DIR_TAB / "T08_evaluasi_per_tahun_ekstrem.csv")
    cm_all = json.loads((DIR_TAB / "T03b_matriks_konfusi_tercile.json").read_text(encoding="utf-8"))

    # --- S01: Kurva Skill vs Horizon (h = 1..12 bulan) dengan CI 95% ---
    fig, ax = plt.subplots(figsize=(11.0, 5.8))
    ax.axhline(0.0, color="#111827", ls="--", lw=1.4, label="Klimatologi Bulan-Kalender (SS = 0)")
    styles = [
        ("SEAS_03_Persistence_Anomali", "Persistence Anomali", "#D97706", "s", "-."),
        ("SEAS_06_Ridge", "Ridge (Full: DAS+ENSO/IOD)", "#1D4ED8", "o", "-"),
        ("SEAS_11_Analog_kNN", "Analog kNN Musiman", "#059669", "^", "--"),
        ("SEAS_13_Ensemble_Analog_Ridge", "Ensemble Analog+Ridge", "#DC2626", "D", "-"),
    ]
    for code, lbl, col, mk, ls in styles:
        sub = df_k[df_k["exp_id"] == code].sort_values("horizon_bln")
        h = sub["horizon_bln"].to_numpy()
        ss = sub["SS_klim"].to_numpy()
        lo = sub["SS_ci95_lo"].to_numpy()
        hi = sub["SS_ci95_hi"].to_numpy()
        ax.plot(h, ss, color=col, marker=mk, ls=ls, lw=1.8, ms=5.5, label=lbl)
        if code == "SEAS_13_Ensemble_Analog_Ridge":
            ax.fill_between(h, lo, hi, color=col, alpha=0.14, label="CI 95% Bootstrap (Ensemble)")
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Horizon Prakiraan (bulan ke depan, h = 1..12)")
    ax.set_ylabel("Skill Score terhadap Klimatologi (SS = 1 − MSE_model / MSE_klim)")
    ax.set_title("Kurva Skill Score vs Horizon 1–12 Bulan (Rolling-Origin 5-Fold 2018–2022)", pad=48, fontweight="bold")
    ax.set_ylim(-0.65, 0.55)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8.5, frameon=True, facecolor="#FFFFFF")
    p1 = DIR_IMG / "S01_skill_vs_horizon_1_12.png"
    fig.savefig(p1, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    shutil.copy2(p1, ART_DIR / p1.name)

    # --- S02: Perbandingan Model (T3_m1..T3_musiman) & Skill per Musim ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    # Panel kiri: T3_musiman semua kandidat (urut SS_klim)
    sub_t3 = df_u[df_u["tugas"] == "T3_musiman"].sort_values("SS_klim", ascending=True)
    y_pos = np.arange(len(sub_t3))
    cols_bar = ["#DC2626" if v < 0 else "#059669" for v in sub_t3["SS_klim"]]
    ax1.axvline(0.0, color="#111827", ls="--", lw=1.2)
    ax1.barh(y_pos, sub_t3["SS_klim"], color=cols_bar, alpha=0.80, height=0.62)
    # Errorbar CI 95%
    xerr_lo = np.maximum(0, sub_t3["SS_klim"] - sub_t3["SS_ci95_lo"])
    xerr_hi = np.maximum(0, sub_t3["SS_ci95_hi"] - sub_t3["SS_klim"])
    ax1.errorbar(sub_t3["SS_klim"], y_pos, xerr=[xerr_lo, xerr_hi], fmt="none", ecolor="#1F2937", elinewidth=1.0, capsize=2.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x.replace("SEAS_", "") for x in sub_t3["exp_id"]], fontsize=8.2)
    ax1.set_xlabel("SS vs Klimatologi (+ CI 95% Block Bootstrap)")
    ax1.set_title("T3-Musiman (Rata-rata m+1..m+3)\nTerseleksi dari 13 Kandidat", fontweight="bold")

    # Panel kanan: Skill per musim (Hujan vs Kemarau) untuk 4 tugas utama (Ensemble Analog+Ridge)
    sub_m = df_m[df_m["exp_id"] == "SEAS_13_Ensemble_Analog_Ridge"]
    tg_ord = ["T3_m1", "T3_m2", "T3_m3", "T3_musiman"]
    x = np.arange(len(tg_ord))
    w = 0.34
    ss_huj = [float(sub_m[(sub_m["tugas"] == t) & (sub_m["musim"].str.contains("Hujan"))]["SS_klim"].iloc[0]) for t in tg_ord]
    ss_kem = [float(sub_m[(sub_m["tugas"] == t) & (sub_m["musim"].str.contains("Kemarau"))]["SS_klim"].iloc[0]) for t in tg_ord]
    ax2.axhline(0.0, color="#111827", ls="--", lw=1.2)
    ax2.bar(x - w / 2, ss_huj, width=w, color="#2563EB", label="Musim Hujan (Nov–Apr)")
    ax2.bar(x + w / 2, ss_kem, width=w, color="#F59E0B", label="Musim Kemarau (Mei–Okt)")
    for xi, vh, vk in zip(x, ss_huj, ss_kem):
        ax2.text(xi - w / 2, vh + (0.02 if vh >= 0 else -0.04), f"{vh:+.2f}", ha="center", va="bottom" if vh >= 0 else "top", fontsize=8.0)
        ax2.text(xi + w / 2, vk + (0.02 if vk >= 0 else -0.04), f"{vk:+.2f}", ha="center", va="bottom" if vk >= 0 else "top", fontsize=8.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["m+1", "m+2", "m+3", "Rata2 3 Bln"])
    ax2.set_ylabel("SS vs Klimatologi")
    ax2.set_ylim(-0.18, 0.62)
    ax2.set_title("Skill per Musim Target\n(SEAS_13 Ensemble Analog+Ridge)", pad=34, fontweight="bold")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.2, frameon=True, facecolor="#FFFFFF")
    p2 = DIR_IMG / "S02_perbandingan_model_dan_musim.png"
    fig.savefig(p2, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    shutil.copy2(p2, ART_DIR / p2.name)

    # --- S03: Prakiraan vs Observasi Bulanan (T3_musiman) + Panel Ablasi ENSO/IOD ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 8.2), gridspec_kw={"height_ratios": [1.3, 1.0]})
    fig.subplots_adjust(hspace=0.46)

    dp_ens = pd.read_csv(DIR_PRED / "SEAS_13_Ensemble_Analog_Ridge_T3_musiman_rolling.csv")
    dp_rid = pd.read_csv(DIR_PRED / "SEAS_06_Ridge_T3_musiman_rolling.csv")
    dp_ens["ym"] = pd.to_datetime(dp_ens["ym"])
    dp_rid["ym"] = pd.to_datetime(dp_rid["ym"])

    ax1.plot(dp_ens["ym"], dp_ens["y_obs"], color="#111827", lw=2.0, marker="o", ms=3.5, label="Observasi Q_mean(m+1..m+3)")
    ax1.plot(dp_ens["ym"], dp_ens["y_klim"], color="#6B7280", lw=1.4, ls="--", label="Klimatologi Bulan-Kalender")
    ax1.plot(dp_rid["ym"], dp_rid["y_pred"], color="#1D4ED8", lw=1.3, ls="-.", label="SEAS_06 Ridge")
    ax1.plot(dp_ens["ym"], dp_ens["y_pred"], color="#DC2626", lw=1.7, label="SEAS_13 Ensemble Analog+Ridge")
    ax1.set_ylabel("Debit Rata-rata 3 Bulan (m³/s)")
    ax1.set_xlabel("Bulan Terbit Prakiraan (T = akhir bulan m)")
    ax1.set_title("Prakiraan vs Observasi Debit Musiman 3-Bulanan (Rolling-Origin 2018–2022)", pad=32, fontweight="bold")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.5, frameon=True, facecolor="#FFFFFF")

    # Panel bawah: Ablasi DAS vs ENSO/IOD (Ridge)
    sub_a = df_a[df_a["model"] == "SEAS_06_Ridge"]
    tg_ord = ["T3_m1", "T3_m2", "T3_m3", "T3_musiman"]
    x = np.arange(len(tg_ord))
    w = 0.25
    grps = [
        ("+Kondisi Awal DAS saja", "#2563EB"),
        ("+ENSO/IOD/MJO saja", "#D97706"),
        ("+DAS + ENSO/IOD/MJO", "#059669"),
    ]
    ax2.axhline(0.0, color="#111827", ls="--", lw=1.2)
    for gi, (glbl, gcol) in enumerate(grps):
        vals = [float(sub_a[(sub_a["tugas"] == t) & (sub_a["grup_fitur"] == glbl)]["SS_klim"].iloc[0]) for t in tg_ord]
        ax2.bar(x + (gi - 1) * w, vals, width=w, color=gcol, label=glbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["m+1", "m+2", "m+3", "Rata-rata 3 Bln (T3)"])
    ax2.set_ylabel("SS vs Klimatologi")
    ax2.set_title("Uji Ablasi Sumber Skill: Kondisi Awal DAS vs Indeks Iklim ENSO/IOD/MJO (SEAS_06 Ridge)", pad=30, fontweight="bold")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8.4, frameon=True, facecolor="#FFFFFF")

    p3 = DIR_IMG / "S03_prakiraan_vs_observasi_bulanan.png"
    fig.savefig(p3, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    shutil.copy2(p3, ART_DIR / p3.name)

    # --- S04: Heatmap Konfusi Tercile + Evaluasi Per Tahun Ekstrem (El Nino 2015, La Nina 2020-2021) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [0.9, 1.35]})
    fig.subplots_adjust(wspace=0.30)

    cm_key = "SEAS_15_Tercile_Ordinal_T3_musiman_rolling"
    if cm_key not in cm_all:
        cm_key = list(cm_all.keys())[0]
    cm = np.asarray(cm_all[cm_key], dtype=int)
    im = ax1.imshow(cm, cmap="Blues")
    cls_lbl = ["Bawah\n(<P33)", "Normal\n(P33–P67)", "Atas\n(>P67)"]
    ax1.set_xticks([0, 1, 2]); ax1.set_xticklabels(cls_lbl)
    ax1.set_yticks([0, 1, 2]); ax1.set_yticklabels(cls_lbl)
    ax1.set_xlabel("Prediksi Tercile")
    ax1.set_ylabel("Observasi Tercile")
    ax1.set_title("Matriks Konfusi Tercile T3-Musiman\n(SEAS_15 Ordinal, Rolling-Origin)", fontweight="bold")
    ax1.grid(False)
    for i in range(3):
        for j in range(3):
            ax1.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() * 0.5 else "#111827", fontsize=12, fontweight="bold")

    # Panel kanan: Rata-rata Q_obs vs Q_klim vs Q_pred per tahun (LOYO T3_musiman)
    sub_e = df_e[df_e["exp_id"] == "SEAS_13_Ensemble_Analog_Ridge"].sort_values("tahun")
    yrs = sub_e["tahun"].to_numpy()
    x = np.arange(len(yrs))
    w = 0.26
    ax2.bar(x - w, sub_e["Q_obs_mean"], width=w, color="#111827", label="Observasi")
    ax2.bar(x, sub_e["Q_klim_mean"], width=w, color="#9CA3AF", label="Klimatologi")
    ax2.bar(x + w, sub_e["Q_pred_mean"], width=w, color="#DC2626", label="Ensemble Analog+Ridge")
    ax2.set_xticks(x)
    xlbl = [f"{y}\n(ElNino)" if y == 2015 else (f"{y}\n(LaNina)" if y in (2020, 2021) else str(y)) for y in yrs]
    ax2.set_xticklabels(xlbl, fontsize=8.3)
    ax2.set_ylabel("Rata-rata Debit T3 (m³/s)")
    ax2.set_title("Kinerja Per Tahun & Tahun Ekstrem (LOYO, Gap 3 Bln 2 Sisi)", pad=30, fontweight="bold")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8.4, frameon=True, facecolor="#FFFFFF")

    p4 = DIR_IMG / "S04_tercile_heatmap_dan_tahun_ekstrem.png"
    fig.savefig(p4, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    shutil.copy2(p4, ART_DIR / p4.name)

    print(f"=== 4 GAMBAR SEASONAL 300 DPI SELESAI -> {DIR_IMG} ===")


if __name__ == "__main__":
    main()
