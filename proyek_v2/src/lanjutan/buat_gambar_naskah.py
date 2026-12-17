"""
Pembuatan 9 Gambar Siap-Skripsi (PNG 300 dpi, Label Bahasa Indonesia, Satuan Jelas)
===================================================================================
Disimpan ke `proyek_v2/results/naskah/gambar/`. TIDAK menjalankan eksperimen atau mengubah hasil.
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
import yaml

ROOT_V2 = Path(r"D:\7. Machine Learning Hidrologi\proyek_v2")
RES = ROOT_V2 / "results"
OUT_IMG = RES / "naskah" / "gambar"
OUT_IMG.mkdir(parents=True, exist_ok=True)
OOF_BEKU = RES / "beku_holdout" / "oof_cv"
BOBOT_BEKU = RES / "beku_holdout" / "bobot"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def nse_fn(y: np.ndarray, p: np.ndarray) -> float:
    return float(1.0 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2))


def main() -> None:
    cfg = yaml.safe_load((ROOT_V2 / "config.yaml").read_text(encoding="utf-8"))
    b7 = json.loads((RES / "blok7_ringkasan.json").read_text(encoding="utf-8"))

    # Muat OOF 5 model beku untuk A & B
    oofs = {"A": {}, "B": {}}
    for sk in ("A", "B"):
        for nm in ("Persistence", "Ridge_FS3", "CatBoost_FS2", "MLP_FS2", "Ensemble_NNLS"):
            d = pd.read_parquet(OOF_BEKU / f"{nm}_oof_{sk}.parquet")
            d["tanggal"] = pd.to_datetime(d["tanggal"])
            oofs[sk][nm] = d

    # --- G01: Hidrograf contoh A & B dengan interval Conformal 80% & 90% (Musim Banjir Feb-Mei 2019) ---
    fig, axes = plt.subplots(2, 1, figsize=(11.6, 8.8), sharex=True)
    fig.subplots_adjust(hspace=0.48, top=0.88)
    for ax, sk, judul in [
        (axes[0], "A", "Skenario A — Prakiraan Murni (Terbit 18:00 WIB hari t)"),
        (axes[1], "B", "Skenario B — Mode Nowcast (Terbit 07:00 WIB hari t+1)"),
    ]:
        ens_cfg = json.loads((BOBOT_BEKU / f"ensemble_nnls_bobot_{sk}.json").read_text(encoding="utf-8"))
        q80, q90 = ens_cfg["conformal_q80_m3s"], ens_cfg["conformal_q90_m3s"]
        df_e = oofs[sk]["Ensemble_NNLS"]
        df_r = oofs[sk]["Ridge_FS3"]
        m = (df_e["tanggal"] >= "2019-02-01") & (df_e["tanggal"] <= "2019-05-15")
        sub_e, sub_r = df_e[m], df_r[m]
        t = sub_e["tanggal"]
        p = sub_e["pred_h1"].to_numpy()
        ax.fill_between(t, np.maximum(p - q90, 0), p + q90, color="#9ecae1", alpha=0.35, label=f"Interval Conformal 90% (±{q90:.1f} m³/s)")
        ax.fill_between(t, np.maximum(p - q80, 0), p + q80, color="#4292c6", alpha=0.35, label=f"Interval Conformal 80% (±{q80:.1f} m³/s)")
        ax.plot(t, sub_e["obs_h1"], color="black", lw=1.6, label="Observasi PDA Nanjung")
        ax.plot(t, p, color="#d94801", lw=1.4, label="Prediksi Ensemble NNLS")
        ax.plot(t, sub_r["pred_h1"], color="#238b45", lw=1.0, ls="--", alpha=0.85, label="Prediksi Ridge FS3")
        ax.set_title(judul, pad=40, fontweight="bold")
        ax.set_ylabel("Debit (m³/s)")
        ax.set_ylim(0, 415)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3,
            fontsize=8.5,
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
        )
    axes[1].set_xlabel("Tanggal (Musim Banjir 2019)")
    fig.suptitle("Hidrograf Contoh Observasi vs Prediksi dengan Interval Conformal (h = 1 hari)", y=0.985, fontsize=12.5, fontweight="bold")
    fig.savefig(OUT_IMG / "G01_hidrograf_contoh_A_dan_B_conformal.png")
    plt.close(fig)

    # --- G02: Scatter Observasi vs Prediksi (A & B, Ridge FS3, CatBoost FS2, MLP FS2, Ensemble NNLS) ---
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.0), sharex=True, sharey=True)
    mdls = [("Ridge_FS3", "Ridge FS3"), ("CatBoost_FS2", "CatBoost FS2"), ("MLP_FS2", "MLP FS2"), ("Ensemble_NNLS", "Ensemble NNLS")]
    for ri, (sk, sk_lbl) in enumerate([("A", "Skenario A (Prakiraan)"), ("B", "Skenario B (Nowcast)")]):
        for ci, (mk, mlbl) in enumerate(mdls):
            ax = axes[ri, ci]
            df = oofs[sk][mk]
            y, p = df["obs_h1"].to_numpy(), df["pred_h1"].to_numpy()
            p90 = float(np.percentile(y, 90))
            ax.scatter(y, p, s=10, alpha=0.45, color="#2b8cbe" if sk == "A" else "#238b45", edgecolors="none")
            ax.plot([0, 400], [0, 400], "k--", lw=1.0, label="Garis 1:1")
            ax.axvline(p90, color="#e34a33", ls=":", lw=0.9)
            ax.set_title(f"{mlbl}\nNSE={nse_fn(y,p):.4f} | RMSE={np.sqrt(np.mean((y-p)**2)):.1f}", fontsize=9.5)
            ax.set_xlim(0, 400); ax.set_ylim(0, 400)
            if ci == 0:
                ax.set_ylabel(f"{sk_lbl}\nPrediksi (m³/s)")
            if ri == 1:
                ax.set_xlabel("Observasi (m³/s)")
    fig.suptitle("Diagram Pencar Observasi vs Prediksi Debit Harian OOF (n = 1.441 hari; garis titik = P90)", y=1.01, fontsize=12, fontweight="bold")
    fig.savefig(OUT_IMG / "G02_scatter_obs_vs_prediksi.png")
    plt.close(fig)

    # --- G03: NSE per Fold dan per Tahun (A & B) ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    plot_mdls = [("Persistence", "#737373"), ("Ridge_FS3", "#238b45"), ("CatBoost_FS2", "#fe9929"), ("MLP_FS2", "#6a51a3"), ("Ensemble_NNLS", "#d94801")]
    for ri, (sk, sk_lbl) in enumerate([("A", "Skenario A (Prakiraan)"), ("B", "Skenario B (Nowcast)")]):
        # Kiri: Per Fold
        ax = axes[ri, 0]
        x = np.arange(4)
        w = 0.16
        for j, (mk, col) in enumerate(plot_mdls):
            df = oofs[sk][mk]
            vals = []
            for f in cfg["validasi"]["folds_cv"]:
                sub = df[(df["tanggal"] >= f["val_awal"]) & (df["tanggal"] <= f["val_akhir"])]
                vals.append(nse_fn(sub["obs_h1"].to_numpy(), sub["pred_h1"].to_numpy()))
            ax.bar(x + (j - 2) * w, vals, width=w, color=col, label=mk.replace("_", " "))
        ax.set_xticks(x); ax.set_xticklabels(["Fold 1\n(17/18)", "Fold 2\n(18/19)", "Fold 3\n(19/20)", "Fold 4\n(20/21)"])
        ax.set_ylim(0.55, 0.95); ax.set_ylabel("NSE")
        ax.set_title(f"{sk_lbl} — NSE per Fold")
        if ri == 0:
            ax.legend(fontsize=8, ncol=3, loc="lower left")

        # Kanan: Per Tahun Kalender (2017-2021)
        ax2 = axes[ri, 1]
        yrs = [2017, 2018, 2019, 2020, 2021]
        x2 = np.arange(len(yrs))
        for j, (mk, col) in enumerate(plot_mdls):
            df = oofs[sk][mk]
            vals = []
            for yr in yrs:
                sub = df[df["tanggal"].dt.year == yr]
                vals.append(nse_fn(sub["obs_h1"].to_numpy(), sub["pred_h1"].to_numpy()))
            ax2.bar(x2 + (j - 2) * w, vals, width=w, color=col, label=mk.replace("_", " "))
        ax2.set_xticks(x2); ax2.set_xticklabels([str(y) for y in yrs])
        ax2.set_ylim(0.50, 0.95); ax2.set_ylabel("NSE")
        ax2.set_title(f"{sk_lbl} — NSE per Tahun Kalender")
    fig.suptitle("Perbandingan NSE per Fold dan per Tahun Kalender (h = 1 hari, m³/s)", y=1.01, fontsize=12, fontweight="bold")
    fig.savefig(OUT_IMG / "G03_nse_per_fold_dan_per_tahun.png")
    plt.close(fig)

    # --- G04: ΔNSE vs Persistence dengan CI 95% (4-Fold & OOF, A & B) ---
    data_g4 = [
        ("Ridge FS3 (A)", 0.0304, 0.0087, 0.0539, 0.0169, 0.0019, 0.0376),
        ("CatBoost FS2 (A)", 0.0424, 0.0225, 0.0691, 0.0239, 0.0065, 0.0478),
        ("Ens. Median (A)", 0.0390, 0.0227, 0.0607, 0.0247, 0.0120, 0.0430),
        ("Ens. SuperLearner (A)", 0.0377, 0.0194, 0.0598, 0.0240, 0.0107, 0.0428),
        ("Ridge FS3 (B-Nowcast)", 0.0920, 0.0570, 0.1394, 0.0606, 0.0373, 0.0959),
        ("CatBoost FS2 (B-Nowcast)", 0.0844, 0.0564, 0.1255, 0.0561, 0.0356, 0.0873),
        ("Ens. Median (B-Nowcast)", 0.0933, 0.0637, 0.1366, 0.0634, 0.0431, 0.0959),
        ("Ens. SuperLearner (B-Nowcast)", 0.0919, 0.0618, 0.1363, 0.0622, 0.0418, 0.0942),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    y_pos = np.arange(len(data_g4))
    lbls = [d[0] for d in data_g4]
    f4_m = [d[1] for d in data_g4]; f4_lo = [d[1]-d[2] for d in data_g4]; f4_hi = [d[3]-d[1] for d in data_g4]
    oof_m = [d[4] for d in data_g4]; oof_lo = [d[4]-d[5] for d in data_g4]; oof_hi = [d[6]-d[4] for d in data_g4]
    ax.errorbar(f4_m, y_pos - 0.14, xerr=[f4_lo, f4_hi], fmt="o", color="#2171b5", capsize=4, label="Rata-rata 4-Fold (CI 95%)")
    ax.errorbar(oof_m, y_pos + 0.14, xerr=[oof_lo, oof_hi], fmt="s", color="#d94801", capsize=4, label="OOF Gabungan (CI 95%)")
    ax.axvline(0.0, color="black", ls="--", lw=1.0)
    ax.axhline(3.5, color="gray", ls=":", lw=1.0)
    ax.set_yticks(y_pos); ax.set_yticklabels(lbls); ax.invert_yaxis()
    ax.set_xlabel("ΔNSE terhadap Persistence (Block Bootstrap 14 hari, 1.000 ulangan)")
    ax.set_title("Peningkatan Kinerja (ΔNSE + CI 95%) terhadap Persistence — Terseleksi dari >190 Kandidat")
    ax.legend(loc="lower right")
    fig.savefig(OUT_IMG / "G04_delta_nse_vs_persistence_CI.png")
    plt.close(fig)

    # --- G05: Respons Debit terhadap Hujan Skenario B (mode kontrafaktual, dengan penanda EKSTRAP) ---
    p_vals = np.array([0, 5, 10, 20, 50, 100])
    curves = {
        "Q_P25 (29,0 m³/s)": ([-0.2, 4.2, 9.7, 15.7, 42.8, 46.0], [2.9, 9.1, 15.0, 26.2, 54.4, 84.6], [False, False, False, False, True, True], "#1b9e77"),
        "Q_P50 (55,5 m³/s)": ([-3.7, 4.2, 10.0, 17.7, 42.9, 50.6], [-2.0, 5.2, 11.2, 24.3, 58.4, 97.3], [False, False, False, False, False, True], "#386cb0"),
        "Q_P75 (105,0 m³/s)": ([-13.8, -6.6, 2.6, 18.2, 43.1, 54.1], [-11.7, -1.1, 8.8, 20.8, 65.9, 123.2], [False, False, False, False, False, True], "#f0027f"),
        "Q_P90 (173,6 m³/s)": ([-32.2, -21.2, -6.1, 15.9, 43.6, 55.8], [-23.2, -12.4, 5.8, 25.8, 76.3, 159.0], [False, False, False, False, False, True], "#d95f02"),
    }
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for lbl, (lo, hi, ex, col) in curves.items():
        lo_a, hi_a = np.array(lo), np.array(hi)
        mid = 0.5 * (lo_a + hi_a)
        ax.fill_between(p_vals, lo_a, hi_a, color=col, alpha=0.18)
        ax.plot(p_vals, mid, "-o", color=col, lw=1.8, label=lbl)
        for pv, mv, is_ex in zip(p_vals, mid, ex):
            if is_ex:
                ax.scatter([pv], [mv], marker="x", s=70, color="red", zorder=6)
    ax.axvspan(45, 105, color="#fee0d2", alpha=0.35, label="Zona Jarang / Ekstrapolasi ([EKSTRAP], n ≤ 4)")
    ax.axhline(0, color="black", ls="--", lw=0.9)
    ax.text(72, 138, "[EKSTRAP]\nn = 0–4 kejadian", color="#cb181d", fontweight="bold", fontsize=9, ha="center")
    ax.set_xlabel("Curah Hujan DAS Skenario B (mm/hari)")
    ax.set_ylabel("Perubahan Debit ΔQ = Q(t+1) − Q(t) (m³/s)")
    ax.set_title("Respons Debit terhadap Hujan — Skenario B (Nowcast, Mode Kontrafaktual 3 Keluarga Model)")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.savefig(OUT_IMG / "G05_respons_debit_hujan_skenario_B.png")
    plt.close(fig)

    # --- G06: Korelasi Silang Hujan-Debit per Lag & Musim (EXP_part277) ---
    lags = [0, 1, 2, 3, 5, 7, 10, 15]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for ax, sk, judul in [
        (axes[0], "Skenario_A", "Skenario A (Prakiraan Murni, 18:00 WIB t)"),
        (axes[1], "Skenario_B", "Skenario B (Nowcast, 07:00 WIB t+1)"),
    ]:
        for mus, col, mk in [("Hujan (Nov-Apr)", "#2171b5", "o"), ("Kemarau (Mei-Okt)", "#d94801", "s")]:
            d_m = b7["EXP_part277_korelasi_lag_musim"][sk][mus]
            r_p = [d_m[f"lag_{l}"]["pearson"] for l in lags]
            r_par = [d_m[f"lag_{l}"]["parsial_ctrl_Qt"] for l in lags]
            ax.plot(lags, r_p, f"-{mk}", color=col, lw=1.6, label=f"{mus} — Pearson r")
            ax.plot(lags, r_par, f"--{mk}", color=col, lw=1.3, alpha=0.8, label=f"{mus} — Parsial (kontrol Q(t))")
        ax.axhline(0, color="black", ls=":", lw=0.9)
        ax.set_xlabel("Lag Hujan (hari)")
        ax.set_title(judul)
        ax.set_xticks(lags)
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("Koefisien Korelasi")
    fig.suptitle("Korelasi Silang & Korelasi Parsial Hujan DAS terhadap Debit Q(t+1) per Lag dan Musim", y=1.02, fontsize=12, fontweight="bold")
    fig.savefig(OUT_IMG / "G06_korelasi_silang_hujan_debit.png")
    plt.close(fig)

    # --- G07: SHAP & Permutation Importance (EXP_part279) ---
    imp = b7["EXP_part279_interpretabilitas"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, key, xlabel, col in [
        (axes[0], "top_12_shap_mean_abs", "Rata-rata |SHAP| (Skala log1p Q)", "#2b8cbe"),
        (axes[1], "top_12_permutation_importance", "Penurunan NSE (Permutation Importance)", "#238b45"),
    ]:
        pairs = imp[key][::-1]
        names = [p[0] for p in pairs]
        vals = [p[1] for p in pairs]
        ax.barh(names, vals, color=col, alpha=0.85)
        ax.set_xlabel(xlabel)
        ax.set_title(f"Top 12 Fitur — {xlabel.split('(')[0].strip()}")
    fig.suptitle("Interpretabilitas Model CatBoost FS2 (Skenario A, Validasi Internal)", y=1.01, fontsize=12, fontweight="bold")
    fig.savefig(OUT_IMG / "G07_shap_dan_permutation_importance.png")
    plt.close(fig)

    # --- G08: Kurva Pelatihan Contoh (dari results/lanjutan/history/) ---
    hist_dir = RES / "lanjutan" / "history"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    hist_specs = [
        ("EXP_part290_Pretrain_LSTM_A_f4_s42.csv", "Pretrain LSTM (1918–2022)", "#2171b5"),
        ("EXP_part292_Scratch_LSTM_A_f4_s42.csv", "Scratch LSTM (Ablasi)", "#d94801"),
        ("EXP_part294_Kratzert_LSTM_A_f4_s42.csv", "Kratzert Multi-Horizon LSTM", "#238b45"),
        ("EXP_part296_iTransformer_A_f4_s42.csv", "iTransformer + Kovariat", "#6a51a3"),
    ]
    for fn, lbl, col in hist_specs:
        fp = hist_dir / fn
        if fp.exists():
            dh = pd.read_csv(fp)
            axes[0].plot(dh["epoch"], dh["train_loss"], "--", color=col, alpha=0.65)
            axes[0].plot(dh["epoch"], dh["val_loss"], "-", color=col, lw=1.6, label=f"{lbl} (val)")
            axes[1].plot(dh["epoch"], dh["val_NSE"], "-o", ms=3, color=col, lw=1.5, label=lbl)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss MSE (Skala log-rasio)")
    axes[0].set_title("Kurva Loss Pelatihan (putus-putus) & Validasi (solid)")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("NSE Validasi Internal (m³/s)")
    axes[1].set_title("Perkembangan NSE Validasi Internal (Fold 4, Seed 42, Skenario A)")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Kurva Pelatihan Contoh Arsitektur Neural (Early Stopping)", y=1.02, fontsize=12, fontweight="bold")
    fig.savefig(OUT_IMG / "G08_kurva_latih_contoh.png")
    plt.close(fig)

    # --- G09: Peta DAS + 72 Sel IMERG + Pos Nanjung (salin resolusi tinggi yang sudah terverifikasi) ---
    peta_src = RES / "plots" / "peta_das_citarum_nanjung_72sel.png"
    if peta_src.exists():
        shutil.copy2(peta_src, OUT_IMG / "G09_peta_das_imerg_pos_nanjung.png")

    print(f"=== 9 GAMBAR 300 DPI SELESAI -> {OUT_IMG} ===")


if __name__ == "__main__":
    main()
