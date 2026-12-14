"""
Generator Butir 2 & Butir 3 — ΔNSE + CI 95% vs Persistence (Kedua Skenario & Kedua Jenis Metrik),
Grafik Kurva Latih & Hidrograf Contoh, Tabel 289+ Eksperimen, dan Laporan Akhir Terpadu.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize

ROOT_V2 = Path(__file__).resolve().parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok2_kompetisi import bangun_fitur_fs
from src.data_pipeline import buat_4fold_rolling_origin
from src.langkah2_3_blok1_das import muat_data_dengan_hujan_das
from src.metrics import hitung_nse


def _boot_vs_persistence_ganda(
    df_eval: pd.DataFrame,
    col_model: str,
    col_pers: str = "pers",
    col_obs: str = "obs",
    block_hari: int = 14,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Hitung ΔNSE + CI 95% terhadap Persistence untuk KEDUA jenis metrik sekaligus:
    1. OOF Gabungan (14-day block bootstrap sejajar tanggal di seluruh 4 fold)
    2. Rata-rata 4-Fold (14-day block bootstrap di dalam masing-masing 4 fold lalu dirata-rata).
    """
    d = df_eval.sort_values("tanggal").reset_index(drop=True)
    y = d[col_obs].to_numpy(dtype=float)
    pm = d[col_model].to_numpy(dtype=float)
    pp = d[col_pers].to_numpy(dtype=float)
    folds = d["fold"].to_numpy()
    n = len(y)
    rng = np.random.default_rng(seed)

    # 1. OOF Gabungan
    d_oof_pt = float(hitung_nse(y, pm) - hitung_nse(y, pp))
    nb_all = int(np.ceil(n / block_hari))
    b_oof = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        st = rng.integers(0, max(1, n - block_hari + 1), size=nb_all)
        idx = np.concatenate([np.arange(s, min(s + block_hari, n)) for s in st])[:n]
        b_oof[b] = hitung_nse(y[idx], pm[idx]) - hitung_nse(y[idx], pp[idx])
    lo_oof, hi_oof = np.percentile(b_oof, [2.5, 97.5])

    # 2. Rata-rata 4-Fold
    f_groups = [(y[folds == f], pm[folds == f], pp[folds == f]) for f in (1, 2, 3, 4)]
    d_4f_pt = float(np.mean([hitung_nse(yf, mf) for yf, mf, _ in f_groups]) - np.mean([hitung_nse(yf, pf) for yf, _, pf in f_groups]))
    b_4f = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        diffs_f = []
        for yf, mf, pf in f_groups:
            nf = len(yf)
            nbf = int(np.ceil(nf / block_hari))
            st = rng.integers(0, max(1, nf - block_hari + 1), size=nbf)
            idx = np.concatenate([np.arange(s, min(s + block_hari, nf)) for s in st])[:nf]
            diffs_f.append(hitung_nse(yf[idx], mf[idx]) - hitung_nse(yf[idx], pf[idx]))
        b_4f[b] = float(np.mean(diffs_f))
    lo_4f, hi_4f = np.percentile(b_4f, [2.5, 97.5])

    return {
        "OOF_gabungan": {"dNSE": round(d_oof_pt, 4), "CI95": [round(float(lo_oof), 4), round(float(hi_oof), 4)]},
        "Rata2_4fold": {"dNSE": round(d_4f_pt, 4), "CI95": [round(float(lo_4f), 4), round(float(hi_4f), 4)]},
    }


def _bangun_prediksi_nested_superlearner_dan_median(cfg: Dict[str, Any], sk: str) -> pd.DataFrame:
    """Merekonstruksi OOF 100% nested (Median & SuperLearner) sejajar dengan Persistence, Ridge FS3, CatBoost FS2."""
    pred_dir = ROOT_V2 / "results" / "pred"
    reg = pd.read_csv(ROOT_V2 / "results" / "registry.csv", dtype=str).fillna("")
    b2_rows = reg[reg["blok"].isin(["Blok 2", "Blok 2 (FS3)"]) & (reg["status"] == "SELESAI")].copy()

    df_h = muat_data_dengan_hujan_das(cfg, sk, include_pda_2014=False)
    df_fs1, _ = bangun_fitur_fs(df_h, "FS1", jendela=7)
    folds_ref = buat_4fold_rolling_origin(df_fs1, cfg)
    base = pd.concat([
        pd.DataFrame({"tanggal": fva["tanggal"].values, "obs": fva["Q_t+1"].values, "pers": fva["debit_t"].values})
        for _, _, fva in folds_ref
    ], ignore_index=True)
    base["tanggal"] = pd.to_datetime(base["tanggal"])
    t = base["tanggal"]
    base["fold"] = np.where(t <= pd.Timestamp("2018-09-30"), 1,
                   np.where(t <= pd.Timestamp("2019-09-30"), 2,
                   np.where(t <= pd.Timestamp("2020-09-30"), 3, 4)))
    y_all = base["obs"].to_numpy(dtype=float)
    folds_arr = base["fold"].to_numpy()

    oof_mat, meta_exp = {}, {}
    for _, r in b2_rows.iterrows():
        eid = r["exp_id"]
        pf = pred_dir / f"{eid}_oof_{sk}.parquet"
        if not pf.exists():
            continue
        de = pd.read_parquet(pf)[["tanggal", "pred_h1"]]
        de["tanggal"] = pd.to_datetime(de["tanggal"])
        m = pd.merge(base[["tanggal"]], de, on="tanggal", how="left")
        if m["pred_h1"].isna().any():
            continue
        oof_mat[eid] = m["pred_h1"].to_numpy(dtype=float)
        meta_exp[eid] = r["model"]

    base["Ridge_FS3"] = oof_mat["EXP_part_FS3_01"]
    base["CatBoost_FS2"] = oof_mat["EXP_part96"]
    base["Ens_Median_Nested"] = 0.0
    base["Ens_SL_Nested"] = 0.0
    base["Conf80_lo"] = 0.0
    base["Conf80_hi"] = 0.0

    for f in (1, 2, 3, 4):
        tr, va = (folds_arr != f), (folds_arr == f)
        ytr = y_all[tr]
        best_fam = {}
        for eid, arr in oof_mat.items():
            fam = meta_exp[eid]
            sc = hitung_nse(ytr, arr[tr])
            if fam not in best_fam or sc > best_fam[fam][0]:
                best_fam[fam] = (sc, eid)
        sel = [kv[1][1] for kv in sorted(best_fam.items(), key=lambda kv: kv[1][0], reverse=True)[:7]]
        Xtr = np.column_stack([oof_mat[e][tr] for e in sel])
        Xva = np.column_stack([oof_mat[e][va] for e in sel])
        base.loc[va, "Ens_Median_Nested"] = np.median(Xva, axis=1)
        res = minimize(lambda w: float(np.mean((Xtr @ w - ytr) ** 2)), np.ones(7) / 7, bounds=[(0, 1)] * 7, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
        w_sl = res.x if res.success else np.ones(7) / 7
        p_va = np.maximum(Xva @ w_sl, 0.0)
        p_tr = np.maximum(Xtr @ w_sl, 0.0)
        r80 = float(np.quantile(np.abs(ytr - p_tr), 0.80))
        base.loc[va, "Ens_SL_Nested"] = p_va
        base.loc[va, "Conf80_lo"] = np.maximum(p_va - r80, 0.0)
        base.loc[va, "Conf80_hi"] = p_va + r80

    return base


def buat_plot_kurva_latih(out_png: Path) -> None:
    """Plot kurva latih (train_loss vs val_loss) dari 6 arsitektur neural Blok 2 (Fold 4, Seed 42, Skenario A)."""
    hist_dir = ROOT_V2 / "results" / "history"
    specs = [
        ("MLP (FS1, log_rasio)", "EXP_part97_A_f4_s42.csv"),
        ("TFT (FS2, log_rasio)", "EXP_part146_A_f4_s42.csv"),
        ("Transformer (FS2, log_rasio)", "EXP_part140_A_f4_s42.csv"),
        ("BiLSTM (FS2, log_rasio)", "EXP_part116_A_f4_s42.csv"),
        ("TCN (FS2, log_rasio)", "EXP_part128_A_f4_s42.csv"),
        ("LSTM (FS2, log_rasio)", "EXP_part104_A_f4_s42.csv"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), dpi=150)
    for ax, (title, fname) in zip(axes.flat, specs):
        fp = hist_dir / fname
        if fp.exists():
            dh = pd.read_csv(fp)
            ax.plot(dh["epoch"], dh["train_loss"], label="Train Loss (MSE)", lw=1.8, color="#2b6cb0")
            ax.plot(dh["epoch"], dh["val_loss"], label="Val Loss (MSE)", lw=1.8, color="#c53030", linestyle="--")
            best_ep = int(dh.loc[dh["val_loss"].idxmin(), "epoch"])
            ax.axvline(best_ep, color="gray", linestyle=":", lw=1.1, label=f"Best ep={best_ep}")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (skala log-rasio)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)
    fig.suptitle("Kurva Pelatihan Model Neural Blok 2 (Skenario A, Fold 4, Seed 42 — Early Stopping)", fontsize=11.5, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[PLOT] Kurva latih disimpan ke {out_png}", flush=True)


def buat_plot_hidrograf(dfA: pd.DataFrame, dfB: pd.DataFrame, out_png: Path) -> None:
    """Plot hidrograf contoh musim banjir 2019 (Jan–Mei 2019, puncak 379 m3/s) untuk Skenario A & B."""
    t0, t1 = pd.Timestamp("2019-01-01"), pd.Timestamp("2019-05-15")
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.2), dpi=150, sharex=True)
    for ax, (df, lbl) in zip(axes, [
        (dfA, "Skenario A (Utama — Terbit 18:00 WIB hari t, OOF 100% Nested)"),
        (dfB, "Skenario B (Pembanding — Terbit 07:00 WIB hari t+1, OOF 100% Nested)"),
    ]):
        seg = df[(df["tanggal"] >= t0) & (df["tanggal"] <= t1)]
        ax.fill_between(seg["tanggal"], seg["Conf80_lo"], seg["Conf80_hi"], color="#bee3f8", alpha=0.55, label="Interval Conformal 80%")
        ax.plot(seg["tanggal"], seg["obs"], color="black", lw=1.8, label="Observasi PDA Nanjung")
        ax.plot(seg["tanggal"], seg["Ridge_FS3"], color="#2b6cb0", lw=1.2, linestyle="--", label="Ridge FS3 (Pembanding Resmi)")
        ax.plot(seg["tanggal"], seg["CatBoost_FS2"], color="#dd6b20", lw=1.2, alpha=0.85, label="CatBoost FS2 (Terseleksi)")
        ax.plot(seg["tanggal"], seg["Ens_SL_Nested"], color="#2f855a", lw=1.5, label="SuperLearner (100% Nested)")
        ax.set_ylabel("Debit Q(t+1) (m³/s)")
        ax.set_title(lbl, fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8, ncol=2)
    axes[-1].set_xlabel("Tanggal (Musim Hujan / Banjir 2019)")
    fig.suptitle("Hidrograf Contoh Prediksi Debit H+1 PDA Citarum-Nanjung (Hindcast IMERG Final Run)", fontsize=12, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[PLOT] Hidrograf contoh disimpan ke {out_png}", flush=True)


def main() -> None:
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 1. Butir 2: ΔNSE + CI 95% vs Persistence (kedua skenario & kedua jenis metrik)
    dfA = _bangun_prediksi_nested_superlearner_dan_median(cfg, "A")
    dfB = _bangun_prediksi_nested_superlearner_dan_median(cfg, "B")
    vs_pers: Dict[str, Any] = {}
    for sk, df in [("Skenario_A", dfA), ("Skenario_B", dfB)]:
        vs_pers[sk] = {}
        for col in ["Ridge_FS3", "CatBoost_FS2", "Ens_Median_Nested", "Ens_SL_Nested"]:
            vs_pers[sk][col] = _boot_vs_persistence_ganda(df, col)
            print(f"  [{sk}] {col:<18} vs Pers | 4-fold={vs_pers[sk][col]['Rata2_4fold']} | OOF={vs_pers[sk][col]['OOF_gabungan']}", flush=True)

    # 2. Plot Kurva Latih & Hidrograf Contoh
    p_kurva = ROOT_V2 / "results" / "plots" / "kurva_latih_neural_blok2.png"
    p_hidro = ROOT_V2 / "results" / "plots" / "hidrograf_contoh_A_dan_B.png"
    buat_plot_kurva_latih(p_kurva)
    buat_plot_hidrograf(dfA, dfB, p_hidro)

    # 3. Ekspor Tabel 289+ Eksperimen yang rapi dengan kolom jenis_metrik & label_seleksi
    reg = pd.read_csv(ROOT_V2 / "results" / "registry.csv", dtype=str).fillna("")
    jenis_list, label_list = [], []
    for _, r in reg.iterrows():
        cv_s = str(r["cv_NSE_h1_mean_std"])
        if "(OOF" in cv_s:
            jenis_list.append("OOF gabungan (4-fold)")
        elif "+-" in cv_s:
            jenis_list.append("Rata-rata 4-fold (Mean +- SD)")
        else:
            jenis_list.append("-")
        if r["blok"].startswith(("Blok 2", "Blok 3", "Blok 5", "Blok 6")) and r["status"] in ("SELESAI", "DITOLAK_PBIAS"):
            label_list.append("terseleksi dari ~150 kandidat")
        else:
            label_list.append("audit/baseline/ditunda")
    reg["jenis_metrik_cv"] = jenis_list
    reg["label_seleksi"] = label_list
    tbl_csv = ROOT_V2 / "results" / "tabel_289_eksperimen.csv"
    reg.to_csv(tbl_csv, index=False)

    # Muat ringkasan revisi untuk tabel Skenario B di laporan akhir
    rev = json.loads((ROOT_V2 / "results" / "revisi_blok3_6_7.json").read_text(encoding="utf-8"))
    b7 = json.loads((ROOT_V2 / "results" / "blok7_ringkasan.json").read_text(encoding="utf-8"))
    b5 = json.loads((ROOT_V2 / "results" / "blok5_ringkasan.json").read_text(encoding="utf-8"))

    # Hitung statistik status registry
    st_counts = reg["status"].value_counts().to_dict()

    # Tulis Laporan Akhir Terpadu Markdown
    md_lines = [
        "# Laporan Akhir Terpadu — Prediksi Debit Harian PDA Citarum-Nanjung (Proyek V2)",
        "",
        "> **Peringatan Ilmiah Wajib:** Seluruh hasil berbasis GPM IMERG Final Run (latensi publikasi ~3,5 bulan) merupakan **hindcast** (evaluasi retrospektif), **bukan kinerja operasional real-time**. Seluruh skor model pemenang berstatus **\"terseleksi dari ~150 kandidat\"** pada 4-fold rolling-origin CV (`2017-10` s.d. `2021-09`, `gap = 3` hari); tidak ada klaim keunggulan tanpa evaluasi pada holdout bersih `2023–2025` (Blok 8 masih `DITUNDA`). **Pembanding resmi:** `Ridge FS3` (`EXP_part_FS3_01`).",
        "",
        "## 1. Definisi Data, Poligon DAS, & Waktu Terbit Prediksi",
        "- **Pos Duga Air (PDA) Citarum-Nanjung:** `lat = -6.941712503936881`, `lon = 107.53616744291782` (konfirmasi BWS: debit harian tanggal `t` = rata-rata pembacaan muka air pukul **07:00, 12:00, 18:00 WIB** hari `t`).",
        "- **Poligon DAS (SRTM 30 m, snap `152,63 m`):** luas `1.746,10 km²` (`+1,64%` vs luas resmi `1.718 km²`; HydroBASINS L12 `1.696,67 km²`, `IoU = 0,8894`), tercakup `100%` oleh kotak unduhan `8×9 = 72` sel IMERG (`29` sel aktif). Validasi 9 tahun (`2013, 2015–2022`, `n = 3.282` hari) terhadap `gpm_mm` lama: **`r = 0,9999`**, `MAE = 0,086 mm`, `0` hari selisih `> 20 mm`.",
        "- **Skenario A (Utama):** hujan `[18:00 WIB t-1, 18:00 WIB t)` → **prediksi diterbitkan `18:00 WIB hari t`**.",
        "- **Skenario B (Pembanding):** hujan `[07:00 WIB t, 07:00 WIB t+1)` (`= 00:00–24:00 UTC t`) → **prediksi diterbitkan `07:00 WIB hari t+1`**.",
        "",
        "## 2. ΔNSE + CI 95% terhadap Persistence (Kedua Skenario & Kedua Jenis Metrik, m³/s)",
        "",
        "| Skenario | Model | Jenis Metrik: **Rata-rata 4-Fold** `ΔNSE vs Persistence [CI 95%]` | Jenis Metrik: **OOF Gabungan** `ΔNSE vs Persistence [CI 95%]` | Label |",
        "|---|---|---|---|---|",
    ]
    for sk_key, sk_lbl in [("Skenario_A", "A (18:00 WIB t)"), ("Skenario_B", "B (07:00 WIB t+1)")]:
        for col, mlbl in [
            ("Ridge_FS3", "Ridge FS3 (Pembanding Resmi)"),
            ("CatBoost_FS2", "CatBoost FS2 (Model Tunggal Terseleksi)"),
            ("Ens_Median_Nested", "Ensemble Median (100% Nested)"),
            ("Ens_SL_Nested", "Ensemble SuperLearner (100% Nested)"),
        ]:
            x4 = vs_pers[sk_key][col]["Rata2_4fold"]
            xo = vs_pers[sk_key][col]["OOF_gabungan"]
            md_lines.append(
                f"| **{sk_lbl}** | {mlbl} | **`{x4['dNSE']:+.4f}`** `[{x4['CI95'][0]:+.4f}, {x4['CI95'][1]:+.4f}]` | "
                f"**`{xo['dNSE']:+.4f}`** `[{xo['CI95'][0]:+.4f}, {xo['CI95'][1]:+.4f}]` | terseleksi dari ~150 kandidat |"
            )

    md_lines.extend([
        "",
        "## 3. Ringkasan Status Registry (324 Baris: 289 Utama + Re-run L + FS3 + Perbaikan)",
        f"- Distribusi status: `{st_counts}`",
        f"- Tabel lengkap seluruh eksperimen (termasuk kolom `status`, `cv_NSE_h1_mean_std`, `jenis_metrik_cv`, `waktu_terbit_prediksi`, dan `label_seleksi`) tersimpan di `proyek_v2/results/tabel_289_eksperimen.csv` dan `proyek_v2/results/registry.csv`.",
        "",
        "## 4. Kurva Pelatihan Neural & Hidrograf Contoh",
        f"- **Kurva latih (6 arsitektur neural Blok 2, Fold 4 Seed 42):** `proyek_v2/results/plots/kurva_latih_neural_blok2.png`",
        f"- **Hidrograf contoh musim banjir 2019 (Skenario A & B + interval conformal 80%):** `proyek_v2/results/plots/hidrograf_contoh_A_dan_B.png`",
        f"- **Peta poligon DAS SRTM 30 m + 72 sel IMERG + Pos Nanjung:** `proyek_v2/results/plots/peta_das_citarum_nanjung_72sel.png`",
        "",
        "## 5. Tabel Hujan–Debit Skenario B (Hujan 07:00 WIB t s.d. 07:00 WIB t+1)",
        "",
        "### A. Observasi Empiris per Kelas Hujan × Debit Awal (`EXP_part276`, Skenario B — `ΔQ [CI 95%] (n)`)",
        "| Kelas Debit Awal `Q(t)` | `1–5 mm` | `5–20 mm` | `20–50 mm` | `>50 mm` |",
        "|---|---|---|---|---|",
    ])
    for qlbl, row in b7["EXP_part276_hari_hujan_kelas"]["Skenario_B"].items():
        md_lines.append(f"| {qlbl} | {row['1-5mm']} | {row['5-20mm']} | {row['20-50mm']} | {row['>50mm']} |")

    md_lines.extend([
        "",
        "### B. Asosiasi Model 3 Keluarga (`EXP_part280`, Mode B — BUKAN Operasional, Skenario B: Rentang `[Ridge Interaksi, CatBoost, MLP 5-Seed]`)",
        "| Debit Awal `Q(t)` | `0 mm` | `5 mm` | `10 mm` | `20 mm` | `50 mm` | `100 mm` |",
        "|---|---|---|---|---|---|---|",
    ])
    for qlbl, row in rev["butir5_EXP_part280_skenarioB_3model"]["tabel"].items():
        md_lines.append(
            f"| {qlbl} | {row['0mm']['rentang']} | {row['5mm']['rentang']} | {row['10mm']['rentang']} | "
            f"{row['20mm']['rentang']} | {row['50mm']['rentang']} | {row['100mm']['rentang']} |"
        )

    md_lines.extend([
        "",
        "## 6. Status ERA5-Land (`FS4`) & Blok 8 (Holdout 2023–2025)",
        "- **ERA5-Land (`FS4`, `EXP_part37`–`39`):** Skrip unduh (`download_era5_land_citarum.py`) dan eksekutor (`eksperimen_fs4_era5.py`) sudah siap, namun unduhan terhenti dengan galat `404` karena `%USERPROFILE%\\.cdsapirc` menunjuk ke endpoint `ewds.climate.copernicus.eu` (bukan `cds.climate.copernicus.eu`). Status tetap **`DITUNDA`** tanpa substitusi data.",
        "- **Blok 8 (`EXP_part281`, Holdout Bersih `2023–2025`):** Tetap **`DITUNDA`** sampai data PDA BWS `2023–2025` tersedia.",
        "",
        "## 7. Daftar Keterbatasan Penelitian (Wajib Dicantumkan)",
        "1. **Hindcast, bukan real-time:** Curah hujan memakai GPM IMERG Final Run V07B (keterlambatan publikasi ~3,5 bulan). Kinerja operasional real-time (memakai IMERG Early/Late Run atau radar/pos telemetri) belum diuji dan berpotensi lebih rendah.",
        "2. **Satu pos duga air (Nanjung):** Seluruh kalibrasi dan evaluasi hanya pada satu outlet (`PDA Citarum-Nanjung`); tidak ada data pos debit hulu atau pencatatan operasi waduk/bendung lokal.",
        "3. **Curah hujan satelit (bukan pos hujan lokal):** Resolusi spasial IMERG `0,1°` (~11 km) dapat meratakan badai konvektif lokal dan memiliki bias orografis di pegunungan Cekungan Bandung.",
        "4. **Tanpa holdout bersih 2023–2025:** Periode uji lama (`2021-10..2022-12`) telah terkontaminasi seleksi pada fase sebelumnya; seluruh peringkat saat ini berasal dari 4-fold CV (`2017-10..2021-09`) sehingga berisiko mengalami *selection bias* dari ~150 kandidat.",
        "5. **Jendela debit harian BWS (07:00, 12:00, 18:00 WIB):** Rata-rata 3 pembacaan siang hari tidak menangkap puncak banjir malam hari (18:00–07:00 WIB) secara langsung dan menciptakan jeda 13 jam antara waktu terbit Skenario A (`18:00 WIB t`) dan Skenario B (`07:00 WIB t+1`).",
        "6. **Ketiadaan kelembapan tanah & ET/PET aktual (ERA5-Land):** Model konseptual GR4J/HBV pada Blok 5 masih memakai PET klimatologi bulanan Cekungan Bandung; integrasi `FS4` menunggu unduhan ERA5-Land.",
        "7. **Poligon DAS turunan DEM SRTM 30 m (`1.746,1 km²`):** Selisih `+1,64%` dari luas resmi `1.718 km²` (`IoU = 0,8894` vs HydroBASINS L12); tetap disarankan diganti poligon resmi BBWS/BIG jika tersedia.",
    ])

    doc_path = ROOT_V2 / "docs" / "Laporan_Akhir_Terpadu_Citarum_Nanjung.md"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text("\n".join(md_lines), encoding="utf-8")

    out_json = ROOT_V2 / "results" / "butir2_vs_persistence.json"
    out_json.write_text(json.dumps(vs_pers, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== LAPORAN AKHIR TERPADU SELESAI -> {doc_path} ===", flush=True)


if __name__ == "__main__":
    main()
