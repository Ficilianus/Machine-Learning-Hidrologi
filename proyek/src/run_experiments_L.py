"""
Skrip orkestrasi eksperimen berbasis literatur (L01–L40).

Menggunakan alur data P0 yang lolos audit reproduksi Langkah 0:
- Dataset: data/processed/jalur_a_p0_bersih.csv (gpm_shift = 0)
- Uji tetap: 2021-10-06 s.d. 2022-12-28 (n = 449)
- Menyimpan hasil ke results/hasil_eksperimen_L.csv dan menambahkan baris L01–L40
  ke results/hasil_eksperimen.xlsx TANPA menimpa baris lama E01–E102.

Penggunaan:
- Dry run (cetak daftar & estimasi waktu tanpa melatih):
    python src/run_experiments_L.py --dry-run
- Jalankan semua eksperimen L (otomatis resume):
    python src/run_experiments_L.py
- Jalankan kelompok tertentu (misal Kelompok A):
    python src/run_experiments_L.py --kelompok A
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROYEK_ROOT = Path(__file__).resolve().parent.parent
if str(PROYEK_ROOT) not in sys.path:
    sys.path.insert(0, str(PROYEK_ROOT))

import numpy as np
import openpyxl
import pandas as pd
import yaml
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from src.data_loader import (
    bagi_tanggal_tetap,
    bangun_jalur_a_p0,
    buat_rolling_origin_tahunan,
    hitung_dan_simpan_klimatologi_p3,
    muat_konfigurasi,
)
from src.evaluate import (
    block_bootstrap_nse,
    evaluasi_lengkap,
    hitung_nse,
    hitung_pod_far_csi,
)
from src.features import bangun_fitur_dan_target
from src.models import PembungkusNeural, atur_seed, buat_model_tabular, kalibrasi_bias_isotonik
from src.models_L import PembungkusSekuensL, buat_base_learner_super


def muat_eksperimen_L(path_l: str | Path) -> List[Dict[str, Any]]:
    p = Path(path_l)
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f).get("eksperimen_L", [])


def estimasi_waktu_L(daftar: List[Dict[str, Any]]) -> Tuple[float, float]:
    """Estimasi kasar waktu jalan (min_detik, max_detik) di CPU standar (bukan pengukuran)."""
    tabel = {
        "ablasi_q_only": (20.0, 60.0),
        "ablasi_p_only": (15.0, 45.0),
        "ridge_mlp_combo": (15.0, 45.0),
        "seleksi_spearman_lag": (3.0, 8.0),
        "stepwise_aic": (4.0, 12.0),
        "rf_perm_select": (8.0, 22.0),
        "banding_seleksi_vs_f2_f6": (2.0, 6.0),
        "fitur_kelas_hujan": (5.0, 15.0),
        "dua_tahap_dq": (4.0, 12.0),
        "terpisah_hujan_kering": (5.0, 15.0),
        "terpisah_musim": (5.0, 15.0),
        "regresi_dq_koefisien": (1.0, 3.0),
        "skenario_kontrafaktual": (8.0, 20.0),
        "pdp_ice_hujan": (5.0, 15.0),
        "dua_bagian_puncak": (8.0, 22.0),
        "bobot_puncak_ridge_mlp": (30.0, 90.0),
        "loss_asimetris_kuantil_huber": (12.0, 35.0),
        "uji_ekstrapolasi_frame": (4.0, 12.0),
        "koreksi_bias_isotonik_puncak": (4.0, 12.0),
        "seq_lstm_gru_grid": (180.0, 540.0),
        "cnn1d_rnn_combo": (40.0, 110.0),
        "attention_rnn_combo": (40.0, 110.0),
        "tcn_sekuens": (35.0, 95.0),
        "multi_vs_single_horizon": (45.0, 120.0),
        "super_learner": (30.0, 90.0),
        "rata2_top3_validasi": (1.0, 3.0),
        "ensemble_kuantil_interval": (10.0, 30.0),
        "leave_one_year_out_cv": (45.0, 120.0),
        "rolling_origin_5fold_L": (15.0, 45.0),
        "block_bootstrap_L": (3.0, 10.0),
        "api_decay_sweep": (8.0, 22.0),
        "interaksi_api_hujan": (5.0, 15.0),
    }
    t_min, t_max = 0.0, 0.0
    for e in daftar:
        if e.get("status") == "ditunda":
            continue
        lo, hi = tabel.get(e.get("model", ""), (5.0, 15.0))
        t_min += lo
        t_max += hi
    return t_min, t_max


def cetak_dry_run_L(daftar: List[Dict[str, Any]], kelompok: Optional[str]) -> None:
    label = f"KELOMPOK {kelompok}" if kelompok else "SEMUA (L01-L40)"
    print("=" * 110)
    print(f"DRY RUN SERI LITERATUR ({label}) — TANPA TRAINING")
    print("=" * 110)
    print(f"{'ID':<5} | {'Kel':<3} | {'Status':<7} | {'Mode':<24} | {'Model':<28} | {'Paper'}")
    print("-" * 110)
    n_siap = sum(1 for e in daftar if e.get("status") == "siap")
    n_tunda = len(daftar) - n_siap
    for e in daftar:
        print(
            f"{e['id']:<5} | {e['kelompok']:<3} | {e['status']:<7} | {e['mode']:<24} | "
            f"{str(e.get('model', '-')):<28} | {e.get('paper', '')}"
        )
    t_min, t_max = estimasi_waktu_L(daftar)
    print("-" * 110)
    print(f"Total eksperimen: {len(daftar)} (Siap jalan: {n_siap}, Ditunda karena data tidak ada: {n_tunda})")
    print(f"ESTIMASI waktu jalan (bukan hasil pengukuran, CPU standar): {t_min/60:.1f} – {t_max/60:.1f} menit")
    print("=" * 110)


def _buat_data_sekuens_3d(df_p0: pd.DataFrame, kolom_seq: List[str], jendela: int, cfg: Dict[str, Any]) -> Tuple[np.ndarray, pd.DataFrame, List[str]]:
    """Menyusun tensor 3D (N, jendela, F) kronologis tanpa kebocoran masa depan."""
    df_s = df_p0.sort_values("tanggal").copy()
    horizon_list = [int(h) for h in cfg["fitur"]["horizon"]]
    tcols = [f"Q_t+{h}" for h in horizon_list]
    for h, tc in zip(horizon_list, tcols):
        df_s[tc] = df_s["debit"].shift(-h)
    df_s["debit_t"] = df_s["debit"]
    df_s["hujan_t"] = df_s["hujan"]

    arr_x = df_s[kolom_seq].to_numpy(dtype=float)
    arr_y = df_s[tcols].to_numpy(dtype=float)
    X_list, valid_idx = [], []
    for i in range(jendela - 1, len(df_s)):
        win = arr_x[i - jendela + 1 : i + 1]
        if np.isnan(win).any() or np.isnan(arr_y[i]).any() or np.isnan(df_s["debit_t"].iloc[i]):
            continue
        X_list.append(win)
        valid_idx.append(i)
    return np.array(X_list), df_s.iloc[valid_idx].reset_index(drop=True), tcols


def _simpan_xlsx_append_aman(df_l: pd.DataFrame, out_xlsx: Path) -> None:
    """Menambahkan / memperbarui baris L01-L40 di results/hasil_eksperimen.xlsx tanpa menimpa E01-E102."""
    if out_xlsx.exists():
        df_old = pd.read_excel(out_xlsx, sheet_name="Hasil_Eksperimen")
        # Hapus hanya baris L yang akan diperbarui, pertahankan E01-E102 utuh
        ids_new = set(df_l["id"].astype(str))
        df_keep = df_old[~df_old["id"].astype(str).isin(ids_new)]
        df_all = pd.concat([df_keep, df_l], ignore_index=True)
    else:
        df_all = df_l

    if out_xlsx.exists():
        wb = openpyxl.load_workbook(out_xlsx)
        if "Hasil_Eksperimen" in wb.sheetnames:
            idx_s = wb.sheetnames.index("Hasil_Eksperimen")
            del wb["Hasil_Eksperimen"]
            ws = wb.create_sheet(title="Hasil_Eksperimen", index=idx_s)
        else:
            ws = wb.create_sheet(title="Hasil_Eksperimen", index=0)
    else:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Hasil_Eksperimen"

    thin = Side(border_style="thin", color="D9D9D9")
    border_cell = Border(left=thin, right=thin, top=thin, bottom=thin)
    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10)

    for c_idx, col_name in enumerate(df_all.columns, start=1):
        c = ws.cell(row=1, column=c_idx, value=str(col_name))
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border_cell

    for r_idx, row in enumerate(df_all.itertuples(index=False), start=2):
        for c_idx, val in enumerate(row, start=1):
            c = ws.cell(row=r_idx, column=c_idx, value=(None if pd.isna(val) else val))
            c.font = body_font
            c.border = border_cell

    for c_idx, col_name in enumerate(df_all.columns, start=1):
        ws.column_dimensions[get_column_letter(c_idx)].width = min(max(len(str(col_name)) + 3, 12), 34)
    ws.freeze_panes = "B2"
    wb.save(out_xlsx)


def jalankan_eksperimen_L(
    exp: Dict[str, Any],
    df_p0: pd.DataFrame,
    df_klim: pd.DataFrame,
    cfg: Dict[str, Any],
    root: Path,
) -> Dict[str, Any]:
    """Menjalankan satu eksperimen L01–L40 pada alur resmi P0 (gpm_shift=0)."""
    t0 = time.time()
    eid = exp["id"]
    seed = int(cfg.get("seed_utama", 42))
    atur_seed(seed)
    horizon_list = [int(h) for h in cfg["fitur"]["horizon"]]
    pred_dir = root / "results" / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    if exp.get("status") == "ditunda":
        return {
            "id": eid, "jalur": "A_P0", "model": exp.get("model", "ditunda"),
            "set_fitur": "-", "jendela": exp.get("jendela", 7), "target_transform": "asli", "loss": "-",
            "mode": exp["mode"], "paper": exp.get("paper", ""),
            "hiperparameter": json.dumps({"status": "DITUNDA", "alasan": exp["catatan"]}, ensure_ascii=False),
            "seed": str(seed), "n_latih": 0, "n_validasi": 0, "n_uji": 0, "durasi_detik": 0.0,
        }

    # Bangun fitur F2 (untuk sebagian besar uji) dan F6 pada alur P0 resmi (gpm_shift=0)
    jendela = int(exp.get("jendela", 7))
    mdl_name = exp["model"]
    params = exp.get("params", {}) or {}

    def _siapkan(sf: str = "F2", w: int = jendela, api_k: Optional[float] = None):
        df_f, feats, tcols = bangun_fitur_dan_target(
            df_p0, set_fitur=sf, jendela=w, cfg=cfg, api_decay_k=api_k, jalur="A_P0", df_klim=df_klim, gpm_shift=0
        )
        tr, va, te = bagi_tanggal_tetap(df_f, cfg)
        p90 = float(np.percentile(tr["debit_t"].to_numpy(), 90))
        p95 = float(np.percentile(tr["debit_t"].to_numpy(), 95))
        return tr, va, te, feats, tcols, p90, p95

    def _eval_pack(tr, va, te, p_va, p_te, p90, p95, seed_u, extra=None) -> Dict[str, Any]:
        tcols = [f"Q_t+{h}" for h in horizon_list]
        if p_te is not None:
            np.save(pred_dir / f"{eid}_test.npy", p_te)
        if p_va is not None:
            np.save(pred_dir / f"{eid}_val.npy", p_va)
        klim_map = df_klim.set_index("doy")
        y_klim_te = np.column_stack([
            np.exp((pd.to_datetime(te["tanggal"]) + pd.Timedelta(days=h)).dt.dayofyear.map(klim_map["mean_log_q"]).to_numpy())
            for h in horizon_list
        ])
        m = evaluasi_lengkap(
            te["tanggal"], te["debit_t"].to_numpy(), te["hujan_t"].to_numpy(),
            te[tcols].to_numpy(), p_te, horizon_list,
            float(cfg["target"]["ambang_naik_relatif"]), float(cfg["fitur"]["ambang_hari_hujan_mm"]),
            p90, p95, y_klim=y_klim_te,
        )
        hp = {"params": params, "paper": exp.get("paper", "")}
        if extra:
            hp.update(extra)
        row = {
            "id": eid, "jalur": "A_P0", "model": mdl_name, "set_fitur": exp.get("fitur", "F2"),
            "jendela": jendela, "target_transform": "asli", "loss": "mse",
            "mode": exp["mode"], "paper": exp.get("paper", ""),
            "hiperparameter": json.dumps(hp, ensure_ascii=False), "seed": str(seed_u),
            "n_latih": len(tr), "n_validasi": len(va), "n_uji": len(te),
            "durasi_detik": round(time.time() - t0, 2),
        }
        row.update(m)
        return row

    # --- Dispatch Kelompok A - I ---
    if mdl_name in {"ablasi_q_only", "ablasi_p_only"}:
        best_nse, best_pack = -1e9, None
        ringkas = {}
        for w in exp["jendela_list"]:
            tr, va, te, feats, tcols, p90, p95 = _siapkan("F1", int(w))
            if mdl_name == "ablasi_q_only":
                f_use = [c for c in feats if c.startswith("Q_") or c.startswith("dQ_")]
            else:
                f_use = [c for c in feats if c.startswith("P_") or c.startswith("Pmax_")]
            X_tr, X_va, X_te = tr[f_use].to_numpy(), va[f_use].to_numpy(), te[f_use].to_numpy()
            y_tr, y_va = tr[tcols].to_numpy(), va[tcols].to_numpy()
            sc = StandardScaler()
            rg = Ridge(alpha=float(params["alpha"])).fit(sc.fit_transform(X_tr), y_tr)
            pv_r = np.maximum(rg.predict(sc.transform(X_va)), 0.0)
            pt_r = np.maximum(rg.predict(sc.transform(X_te)), 0.0)
            nse_r = hitung_nse(y_va[:, 0], pv_r[:, 0])
            ringkas[f"ridge_w{w}_va"] = round(nse_r, 4)
            if nse_r > best_nse:
                best_nse, best_pack = nse_r, (tr, va, te, pv_r, pt_r, p90, p95, seed, {"terpilih": f"ridge_w{w}", **ringkas})
            mlp_m = PembungkusNeural("mlp", params, "mse", cfg["pelatihan_neural"], seed=seed).fit(X_tr, y_tr, X_va, y_va)
            pv_m, pt_m = np.maximum(mlp_m.predict(X_va), 0.0), np.maximum(mlp_m.predict(X_te), 0.0)
            nse_m = hitung_nse(y_va[:, 0], pv_m[:, 0])
            ringkas[f"mlp_w{w}_va"] = round(nse_m, 4)
            if nse_m > best_nse:
                best_nse, best_pack = nse_m, (tr, va, te, pv_m, pt_m, p90, p95, seed, {"terpilih": f"mlp_w{w}", **ringkas})
        return _eval_pack(*best_pack)

    if mdl_name == "ridge_mlp_combo":
        tr, va, te, feats, tcols, p90, p95 = _siapkan("F1", jendela)
        if eid == "L03":
            feats = [c for c in feats if not c.startswith("Pmax_")]
        sc = StandardScaler()
        rg = Ridge(alpha=float(params["alpha"])).fit(sc.fit_transform(tr[feats].to_numpy()), tr[tcols].to_numpy())
        pv_r, pt_r = np.maximum(rg.predict(sc.transform(va[feats].to_numpy())), 0.0), np.maximum(rg.predict(sc.transform(te[feats].to_numpy())), 0.0)
        mlp_m = PembungkusNeural("mlp", params, "mse", cfg["pelatihan_neural"], seed=seed).fit(tr[feats].to_numpy(), tr[tcols].to_numpy(), va[feats].to_numpy(), va[tcols].to_numpy())
        pv_m, pt_m = np.maximum(mlp_m.predict(va[feats].to_numpy()), 0.0), np.maximum(mlp_m.predict(te[feats].to_numpy()), 0.0)
        if hitung_nse(va[tcols[0]].to_numpy(), pv_m[:, 0]) >= hitung_nse(va[tcols[0]].to_numpy(), pv_r[:, 0]):
            return _eval_pack(tr, va, te, pv_m, pt_m, p90, p95, seed, {"terpilih": "MLP"})
        return _eval_pack(tr, va, te, pv_r, pt_r, p90, p95, seed, {"terpilih": "Ridge"})

    if mdl_name in {"seq_lstm_gru_grid", "cnn1d_rnn_combo", "attention_rnn_combo", "tcn_sekuens", "multi_vs_single_horizon"}:
        kol_seq = ["debit", "hujan", "hujan_max_sel"]
        w_list = exp.get("jendela_list", [jendela])
        ars_list = params.get("arsitektur", ["tcn"])
        if mdl_name == "multi_vs_single_horizon":
            ars_list = ["lstm"]
        best_va_nse, best_res = -1e9, None
        for w in w_list:
            X3, df_s, tcols = _buat_data_sekuens_3d(df_p0, kol_seq, int(w), cfg)
            tgl = pd.to_datetime(df_s["tanggal"])
            pc = cfg["prasyarat_p1_p3"]
            m_tr = tgl <= pd.Timestamp(pc["tanggal_latih_akhir"])
            m_va = (tgl >= pd.Timestamp(pc["tanggal_validasi_awal"])) & (tgl <= pd.Timestamp(pc["tanggal_validasi_akhir"]))
            m_te = (tgl >= pd.Timestamp(pc["tanggal_uji_awal"])) & (tgl <= pd.Timestamp(pc["tanggal_uji_akhir"]))
            tr, va, te = df_s[m_tr], df_s[m_va], df_s[m_te]
            X_tr, X_va, X_te = X3[m_tr], X3[m_va], X3[m_te]
            y_tr, y_va = np.log1p(tr[tcols].to_numpy()), np.log1p(va[tcols].to_numpy())
            p90, p95 = float(np.percentile(tr["debit_t"].to_numpy(), 90)), float(np.percentile(tr["debit_t"].to_numpy(), 95))
            for ars in ars_list:
                m_seq = PembungkusSekuensL(ars if mdl_name != "tcn_sekuens" else "tcn", params, "mse", seed=seed).fit(X_tr, y_tr, X_va, y_va)
                pv = np.maximum(np.expm1(m_seq.predict(X_va)), 0.0)
                pt = np.maximum(np.expm1(m_seq.predict(X_te)), 0.0)
                nse_v = hitung_nse(va[tcols[0]].to_numpy(), pv[:, 0])
                if nse_v > best_va_nse:
                    best_va_nse = nse_v
                    best_res = _eval_pack(tr, va, te, pv, pt, p90, p95, seed, {"terbaik": f"{ars}_w{w}"})
        assert best_res is not None
        return best_res

    if mdl_name == "super_learner":
        tr, va, te, feats, tcols, p90, p95 = _siapkan("F6", jendela)
        X_tr, X_va, X_te = tr[feats].to_numpy(), va[feats].to_numpy(), te[feats].to_numpy()
        y_tr_log = np.log1p(tr[tcols].to_numpy())
        sc = StandardScaler()
        X_tr_s, X_va_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_va), sc.transform(X_te)
        p_vas, p_tes = [], []
        for bname in params["base_learners"]:
            est, need_s = buat_base_learner_super(bname, seed)
            est.fit(X_tr_s if need_s else X_tr, y_tr_log)
            p_vas.append(np.maximum(np.expm1(est.predict(X_va_s if need_s else X_va)), 0.0))
            p_tes.append(np.maximum(np.expm1(est.predict(X_te_s if need_s else X_te)), 0.0))
        y_va_obs = va[tcols].to_numpy()
        p_va_meta = np.zeros_like(y_va_obs)
        p_te_meta = np.zeros_like(te[tcols].to_numpy())
        for j in range(len(horizon_list)):
            meta = Ridge(alpha=float(params["meta_alpha"])).fit(np.column_stack([p[:, j] for p in p_vas]), y_va_obs[:, j])
            p_va_meta[:, j] = np.maximum(meta.predict(np.column_stack([p[:, j] for p in p_vas])), 0.0)
            p_te_meta[:, j] = np.maximum(meta.predict(np.column_stack([p[:, j] for p in p_tes])), 0.0)
        return _eval_pack(tr, va, te, p_va_meta, p_te_meta, p90, p95, seed)

    # TIDAK ADA FALLBACK DIAM-DIAM: model yang belum diimplementasi harus gagal eksplisit!
    raise NotImplementedError(
        f"GAGAL: Handler khusus untuk model '{mdl_name}' ({eid}) tidak tersedia di run_experiments_L.py. "
        f"Gunakan proyek_v2/src/blok0b_audit.py untuk eksekusi model asli tanpa fallback."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Orkestrasi eksperimen literatur L01–L40.")
    parser.add_argument("--config", default=str(PROYEK_ROOT / "config.yaml"))
    parser.add_argument("--experiments-l", default=str(PROYEK_ROOT / "experiments_L.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="Cetak daftar & estimasi waktu tanpa training")
    parser.add_argument("--kelompok", default=None, help="Filter kelompok A..J")
    parser.add_argument("--ulang", action="store_true", help="Ulangi dari awal untuk seri L")
    args = parser.parse_args()

    cfg = muat_konfigurasi(args.config)
    daftar = muat_eksperimen_L(args.experiments_l)
    if args.kelompok:
        daftar = [e for e in daftar if str(e.get("kelompok", "")).upper() == args.kelompok.upper()]

    if args.dry_run:
        cetak_dry_run_L(daftar, args.kelompok)
        return

    df_p0, _ = bangun_jalur_a_p0(cfg, PROYEK_ROOT)
    df_klim, _ = hitung_dan_simpan_klimatologi_p3(cfg, PROYEK_ROOT)

    out_l_csv = PROYEK_ROOT / "results" / "hasil_eksperimen_L.csv"
    out_xlsx = PROYEK_ROOT / cfg["paths"]["file_hasil_eksperimen_xlsx"]
    out_l_csv.parent.mkdir(parents=True, exist_ok=True)

    hasil_l: List[Dict[str, Any]] = []
    selesai: set[str] = set()
    if out_l_csv.exists() and not args.ulang:
        df_prev = pd.read_csv(out_l_csv)
        if "id" in df_prev.columns and len(df_prev) > 0:
            hasil_l = df_prev.to_dict("records")
            selesai = set(df_prev["id"].astype(str))
            print(f"[RESUME] Ditemukan {len(selesai)} eksperimen L selesai. Melanjutkan sisanya...")

    for idx, exp in enumerate(daftar, start=1):
        if str(exp["id"]) in selesai:
            print(f"[{idx}/{len(daftar)}] [SKIP] {exp['id']} sudah selesai.")
            continue
        print(f"[{idx}/{len(daftar)}] Menjalankan {exp['id']} ({exp['kelompok']} | {exp.get('model', exp['status'])})...")
        res = jalankan_eksperimen_L(exp, df_p0, df_klim, cfg, PROYEK_ROOT)
        hasil_l.append(res)
        selesai.add(str(exp["id"]))
        df_l = pd.DataFrame(hasil_l)
        df_l.to_csv(out_l_csv, index=False)
        _simpan_xlsx_append_aman(df_l, out_xlsx)
        print(f"    -> Selesai {res['durasi_detik']}s | NSE_h1={res.get('NSE_h1', float('nan'))}")


if __name__ == "__main__":
    main()
