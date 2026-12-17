"""
buat_grafik_data_debit.py
=========================
Membuat grafik 300 dpi profil data debit air PDA BWS Citarum-Nanjung
(2013 & 2015-2022):
  - Panel atas: Deret waktu debit harian + penanda tahun 2014 kosong + P90 + area 4-Fold CV
  - Panel bawah kiri: Histogram distribusi debit (skewed kanan)
  - Panel bawah kanan: Pola musiman bulanan (median + pita P10-P90)
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

SRC_CSV = Path(r"D:\7. Machine Learning Hidrologi\dataset\dataset debit n curah hujan\merged_MA_PUBDEB_GPM_clean.csv")
OUT_PNG = Path(r"D:\7. Machine Learning Hidrologi\proyek_v2\results\naskah\gambar\G11_grafik_data_debit_citarum_nanjung.png")
ART_PNG = Path(r"C:\Users\LEGION\.gemini\antigravity\brain\f3d7d7ed-dec4-4ebd-bdd7-98097a94f3d0\G11_grafik_data_debit_citarum_nanjung.png")


def main() -> None:
    df = pd.read_csv(SRC_CSV)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Reindex kalender penuh agar tahun 2014 tampil sebagai celah (tidak disambung garis lurus)
    full_idx = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df_full = df.set_index("date").reindex(full_idx)
    df_full.index.name = "date"

    q = df["discharge_m3s"].to_numpy(dtype=float)
    q_mean = float(np.mean(q))
    q_med = float(np.median(q))
    q_p90 = float(np.percentile(q, 90))
    q_max = float(np.max(q))
    d_max = df.loc[df["discharge_m3s"].idxmax(), "date"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })

    fig = plt.figure(figsize=(13.0, 8.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.25, 1.0], hspace=0.42, wspace=0.24)

    # --- Panel 1 (Atas penuh): Deret Waktu 2013–2022 ---
    ax1 = fig.add_subplot(gs[0, :])
    ax1.axvspan(pd.Timestamp("2014-01-01"), pd.Timestamp("2014-12-31"), color="#E2E8F0", alpha=0.85, label="Tahun 2014 kosong (tidak diimputasi)")
    ax1.axvspan(pd.Timestamp("2017-10-01"), pd.Timestamp("2021-09-30"), color="#DCFCE7", alpha=0.45, label="Periode Validasi 4-Fold CV (2017-10..2021-09)")
    ax1.plot(df_full.index, df_full["discharge_m3s"], color="#1D4ED8", lw=0.95, label="Debit Harian PDA Nanjung (m³/s)")
    ax1.axhline(q_p90, color="#DC2626", ls="--", lw=1.2, label=f"Ambang P90 Banjir ({q_p90:.1f} m³/s)")
    ax1.axhline(q_mean, color="#D97706", ls=":", lw=1.2, label=f"Rata-rata ({q_mean:.1f} m³/s)")

    # Anotasi puncak maksimum & celah 2014
    ax1.scatter([d_max], [q_max], color="#B91C1C", s=34, zorder=6)
    ax1.annotate(
        f"Maks: {q_max:.1f} m³/s\n({d_max.strftime('%Y-%m-%d')})",
        xy=(d_max, q_max),
        xytext=(d_max + pd.Timedelta(days=110), q_max - 18),
        fontsize=8.5,
        fontweight="bold",
        color="#991B1B",
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0),
    )
    ax1.text(pd.Timestamp("2014-07-01"), 360, "2014\nKosong", ha="center", va="center",
             fontsize=8.5, fontweight="bold", color="#475569")

    ax1.set_title("Deret Waktu Debit Harian PDA Citarum–Nanjung (2013 & 2015–2022, n = 3.282 hari)", pad=38, fontweight="bold")
    ax1.set_ylabel("Debit (m³/s)")
    ax1.set_ylim(0, 435)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # --- Panel 2 (Bawah Kiri): Distribusi Debit ---
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.hist(q, bins=40, color="#3B82F6", alpha=0.75, edgecolor="#FFFFFF", lw=0.5)
    ax2.axvline(q_med, color="#0F766E", ls="-", lw=1.5, label=f"Median: {q_med:.1f} m³/s")
    ax2.axvline(q_mean, color="#D97706", ls="--", lw=1.5, label=f"Rata-rata: {q_mean:.1f} m³/s")
    ax2.axvline(q_p90, color="#DC2626", ls="--", lw=1.5, label=f"P90: {q_p90:.1f} m³/s")
    ax2.set_title("Distribusi Debit Harian (Miring ke Kanan / Right-Skewed)", pad=10, fontweight="bold")
    ax2.set_xlabel("Debit (m³/s)")
    ax2.set_ylabel("Jumlah Hari")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="#FFFFFF")

    # --- Panel 3 (Bawah Kanan): Pola Musiman Bulanan ---
    ax3 = fig.add_subplot(gs[1, 1])
    df["bulan"] = df["date"].dt.month
    grp = df.groupby("bulan")["discharge_m3s"]
    bln = np.arange(1, 13)
    p10 = grp.quantile(0.10).to_numpy()
    p50 = grp.quantile(0.50).to_numpy()
    p90 = grp.quantile(0.90).to_numpy()
    rata = grp.mean().to_numpy()

    ax3.fill_between(bln, p10, p90, color="#93C5FD", alpha=0.45, label="Rentang P10–P90")
    ax3.plot(bln, p50, color="#1D4ED8", lw=2.0, marker="o", ms=4.5, label="Median Bulanan")
    ax3.plot(bln, rata, color="#D97706", lw=1.5, ls="--", marker="s", ms=3.8, label="Rata-rata Bulanan")
    ax3.set_xticks(bln)
    ax3.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"])
    ax3.set_title("Pola Musiman Debit per Bulan (Musim Hujan vs Kemarau)", pad=10, fontweight="bold")
    ax3.set_xlabel("Bulan")
    ax3.set_ylabel("Debit (m³/s)")
    ax3.set_ylim(0, 275)
    ax3.legend(loc="upper center", fontsize=8.5, ncol=2, frameon=True, facecolor="#FFFFFF")

    fig.suptitle("Profil Data Debit Air PDA BWS Citarum–Nanjung (Pos 02-016-04-02)", y=0.985, fontsize=13.5, fontweight="bold")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    shutil.copy2(OUT_PNG, ART_PNG)
    print(f"[OK] Grafik data debit tersimpan -> {OUT_PNG}")


if __name__ == "__main__":
    main()
