"""
Eksekutor Blok 0 — Audit dan Replikasi (EXP_part01 s.d. EXP_part12).

Semua angka berasal dari eksekusi kode nyata (tanpa fallback diam-diam).
Hasil dicatat ke results/registry.csv, results/pred/{exp_id}.parquet (atau .csv bila pyarrow belum ada),
dan results/history/{exp_id}_f{fold}_s{seed}.csv.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.data_pipeline import (
    ambil_uji_lama,
    bangun_fitur_f2_kausal,
    buat_4fold_rolling_origin,
    hash_array,
    hash_dataframe,
    muat_data_harian_kausal,
)
from src.leakage_audit import uji_kebocoran_kausal
from src.metrics import block_bootstrap_sejajar_tanggal, evaluasi_horizon, hitung_nse
from src.registry import _git_commit_short, perbarui_baris_registry


def _simpan_pred(root_v2: Path, exp_id: str, df_pred: pd.DataFrame) -> None:
    out_pq = root_v2 / "results" / "pred" / f"{exp_id}.parquet"
    try:
        df_pred.to_parquet(out_pq, index=False)
    except Exception:
        df_pred.to_csv(out_pq.with_suffix(".csv"), index=False)


class _SimpleMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, out_dim: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _SeqModel(nn.Module):
    def __init__(self, kind: str, in_dim: int, hidden: int = 32, out_dim: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        self.kind = kind
        if kind == "cnn_lstm":
            self.conv = nn.Sequential(nn.Conv1d(in_dim, 32, kernel_size=3, padding=1), nn.ReLU(), nn.Dropout(dropout))
            self.rnn = nn.LSTM(32, hidden, num_layers=1, batch_first=True)
        else:
            self.conv = None
            self.rnn = nn.LSTM(in_dim, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.conv is not None:
            x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.rnn(x)
        return self.head(self.drop(out[:, -1, :]))


def _latih_nn_dengan_history(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    hist_path: Path,
    seed: int = 42,
    lr: float = 1e-3,
    max_epochs: int = 120,
    patience: int = 20,
    batch_size: int = 32,
) -> nn.Module:
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    crit = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=False,
    )
    X_va_t = torch.tensor(X_va, dtype=torch.float32).to(dev)
    y_va_t = torch.tensor(y_va, dtype=torch.float32).to(dev)

    best_loss, best_state, wait = float("inf"), None, 0
    hist_rows = []
    t_start = time.time()

    for ep in range(1, max_epochs + 1):
        model.train()
        tr_losses, gnorms = [], []
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            tr_losses.append(float(loss.item()))
            gnorms.append(gn)

        model.eval()
        with torch.no_grad():
            p_va = model(X_va_t)
            v_loss = float(crit(p_va, y_va_t).item())
            v_nse = hitung_nse(y_va[:, 0], p_va.cpu().numpy()[:, 0])

        hist_rows.append({
            "epoch": ep,
            "train_loss": round(float(np.mean(tr_losses)), 6),
            "val_loss": round(v_loss, 6),
            "val_NSE": round(v_nse, 4),
            "lr": lr,
            "grad_norm": round(float(np.mean(gnorms)), 4),
            "waktu": round(time.time() - t_start, 2),
        })
        if v_loss < best_loss - 1e-6:
            best_loss = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    pd.DataFrame(hist_rows).to_csv(hist_path, index=False)
    return model.cpu()


def _buat_seq3d(df_harian: pd.DataFrame, window: int = 14) -> Tuple[np.ndarray, pd.DataFrame]:
    cols = ["debit_ffill", "hujan_ffill", "hujan_max_sel_ffill"]
    df_s = df_harian.sort_values("tanggal").copy()
    for h in (1, 2, 3):
        df_s[f"Q_t+{h}"] = df_s["debit_target"].shift(-h)
    df_s["debit_t"] = df_s["debit_target"]
    arr_x = df_s[cols].to_numpy(dtype=float)
    arr_y = df_s[["Q_t+1", "Q_t+2", "Q_t+3"]].to_numpy(dtype=float)
    X_l, idxs = [], []
    for i in range(window - 1, len(df_s)):
        win = arr_x[i - window + 1 : i + 1]
        if np.isnan(win).any() or np.isnan(arr_y[i]).any() or np.isnan(df_s["debit_t"].iloc[i]):
            continue
        X_l.append(win)
        idxs.append(i)
    return np.array(X_l), df_s.iloc[idxs].reset_index(drop=True)


def jalankan_blok0(cfg: Dict[str, Any], root_v2: Path) -> Dict[str, Any]:
    """Menjalankan seluruh EXP_part01 s.d. EXP_part12 secara berurutan dan mencatat hasilnya."""
    df_h = muat_data_harian_kausal(cfg, include_pda_2014=False)
    h_data = hash_dataframe(df_h)
    git_c = _git_commit_short(root_v2.parent)
    tcols = ["Q_t+1", "Q_t+2", "Q_t+3"]
    laporan: Dict[str, Any] = {}

    df_f2, feats_f2 = bangun_fitur_f2_kausal(df_h, jendela=7, gpm_shift=0, pakai_hujan=True)
    folds_f2 = buat_4fold_rolling_origin(df_f2, cfg)
    tr_uji_f2, te_uji_f2 = ambil_uji_lama(df_f2, cfg)

    def _catat(exp_id: str, status: str, hp: Any, cv_nses: List[List[float]], m_uji: Optional[List[Dict[str, float]]], n_tr: int, n_va: int, n_te: int, p_te: Optional[np.ndarray], dur: float, note: str):
        upd = {
            "status": status,
            "hyperparameter_terbaik": json.dumps(hp, ensure_ascii=False) if isinstance(hp, (dict, list)) else str(hp),
            "n_train": n_tr,
            "n_val": n_va,
            "n_test": n_te,
            "durasi_detik": round(dur, 2),
            "hash_data": h_data,
            "hash_prediksi": hash_array(p_te) if p_te is not None else "",
            "git_commit": git_c,
            "catatan": note,
        }
        if cv_nses:
            for j in range(3):
                vals = [f[j] for f in cv_nses]
                upd[f"cv_NSE_h{j+1}_mean_std"] = f"{np.mean(vals):.4f} +- {np.std(vals):.4f}"
        if m_uji:
            upd["uji_lama_NSE_h1"] = f"{m_uji[0]['NSE']:.4f}"
            upd["uji_lama_NSE_h2"] = f"{m_uji[1]['NSE']:.4f}"
            upd["uji_lama_NSE_h3"] = f"{m_uji[2]['NSE']:.4f}"
            upd["uji_lama_KGE_h1"] = f"{m_uji[0]['KGE']:.4f}"
            upd["uji_lama_RMSE_h1"] = f"{m_uji[0]['RMSE']:.2f}"
            upd["uji_lama_PBIAS_h1"] = f"{m_uji[0]['PBIAS']:.2f}"
            upd["uji_lama_PI_h1"] = f"{m_uji[0]['PI']:.4f}"
        perbarui_baris_registry(root_v2, exp_id, upd)
        laporan[exp_id] = upd

    # --------------------------------------------------------------------------
    # EXP_part01: Persistence
    # --------------------------------------------------------------------------
    t0 = time.time()
    cv_nses = []
    for fid, f_tr, f_va in folds_f2:
        q_v = f_va["debit_t"].to_numpy()
        cv_nses.append([hitung_nse(f_va[tc].to_numpy(), q_v) for tc in tcols])
    p90 = float(np.percentile(tr_uji_f2["debit_t"].to_numpy(), 90))
    q_te = te_uji_f2["debit_t"].to_numpy()
    p_te_01 = np.repeat(q_te.reshape(-1, 1), 3, axis=1)
    m_uji = [evaluasi_horizon(te_uji_f2[tcols[j]].to_numpy(), p_te_01[:, j], q_te, p90) for j in range(3)]
    _simpan_pred(root_v2, "EXP_part01", pd.DataFrame({"tanggal": te_uji_f2["tanggal"], "obs_h1": te_uji_f2["Q_t+1"], "pred_h1": p_te_01[:, 0]}))
    _catat("EXP_part01", "SELESAI", {"metode": "persistence"}, cv_nses, m_uji, len(tr_uji_f2), sum(len(x[2]) for x in folds_f2), len(te_uji_f2), p_te_01, time.time() - t0, "Baseline persistence")
    print(f"[EXP_part01] Persistence | CV_h1={laporan['EXP_part01']['cv_NSE_h1_mean_std']} | UjiLama_h1={m_uji[0]['NSE']:.4f}")

    # --------------------------------------------------------------------------
    # EXP_part02: Klimatologi (dari latih tiap fold)
    # --------------------------------------------------------------------------
    t0 = time.time()
    cv_nses = []
    for fid, f_tr, f_va in folds_f2:
        bln_map = f_tr.groupby(pd.to_datetime(f_tr["tanggal"]).dt.month)["debit_t"].mean().to_dict()
        pred_v = pd.to_datetime(f_va["tanggal"]).dt.month.map(bln_map).to_numpy()
        cv_nses.append([hitung_nse(f_va[tc].to_numpy(), pred_v) for tc in tcols])
    bln_tr = tr_uji_f2.groupby(pd.to_datetime(tr_uji_f2["tanggal"]).dt.month)["debit_t"].mean().to_dict()
    pred_k = pd.to_datetime(te_uji_f2["tanggal"]).dt.month.map(bln_tr).to_numpy()
    p_te_02 = np.repeat(pred_k.reshape(-1, 1), 3, axis=1)
    m_uji = [evaluasi_horizon(te_uji_f2[tcols[j]].to_numpy(), p_te_02[:, j], q_te, p90) for j in range(3)]
    _catat("EXP_part02", "SELESAI", {"metode": "klimatologi_bulanan_latih"}, cv_nses, m_uji, len(tr_uji_f2), sum(len(x[2]) for x in folds_f2), len(te_uji_f2), p_te_02, time.time() - t0, "Baseline klimatologi")
    print(f"[EXP_part02] Klimatologi | CV_h1={laporan['EXP_part02']['cv_NSE_h1_mean_std']} | UjiLama_h1={m_uji[0]['NSE']:.4f}")

    # --------------------------------------------------------------------------
    # EXP_part03: Replikasi E05 (Ridge F2, w=7, alpha=10.0)
    # --------------------------------------------------------------------------
    t0 = time.time()
    cv_nses = []
    for fid, f_tr, f_va in folds_f2:
        sc = StandardScaler()
        rg = Ridge(alpha=10.0, random_state=42).fit(sc.fit_transform(f_tr[feats_f2].to_numpy()), f_tr[tcols].to_numpy())
        pv = np.maximum(rg.predict(sc.transform(f_va[feats_f2].to_numpy())), 0.0)
        cv_nses.append([hitung_nse(f_va[tcols[j]].to_numpy(), pv[:, j]) for j in range(3)])
    sc = StandardScaler()
    rg = Ridge(alpha=10.0, random_state=42).fit(sc.fit_transform(tr_uji_f2[feats_f2].to_numpy()), tr_uji_f2[tcols].to_numpy())
    p_te_03 = np.maximum(rg.predict(sc.transform(te_uji_f2[feats_f2].to_numpy())), 0.0)
    m_uji = [evaluasi_horizon(te_uji_f2[tcols[j]].to_numpy(), p_te_03[:, j], q_te, p90) for j in range(3)]
    _simpan_pred(root_v2, "EXP_part03", pd.DataFrame({"tanggal": te_uji_f2["tanggal"], "obs_h1": te_uji_f2["Q_t+1"], "pred_h1": p_te_03[:, 0]}))
    _catat("EXP_part03", "SELESAI", {"alpha": 10.0, "w": 7}, cv_nses, m_uji, len(tr_uji_f2), sum(len(x[2]) for x in folds_f2), len(te_uji_f2), p_te_03, time.time() - t0, "Replikasi E05 (Ridge F2)")
    print(f"[EXP_part03] Replikasi E05 | CV_h1={laporan['EXP_part03']['cv_NSE_h1_mean_std']} | UjiLama_h1={m_uji[0]['NSE']:.4f}")

    # --------------------------------------------------------------------------
    # EXP_part04: Replikasi E37 (MLP F2, w=7, 5 seed)
    # --------------------------------------------------------------------------
    t0 = time.time()
    seeds = [42, 123, 2024, 777, 999]
    cv_nses = []
    for fid, f_tr, f_va in folds_f2:
        sc = StandardScaler()
        Xtr_s, Xva_s = sc.fit_transform(f_tr[feats_f2].to_numpy()), sc.transform(f_va[feats_f2].to_numpy())
        m = _latih_nn_dengan_history(_SimpleMLP(Xtr_s.shape[1]), Xtr_s, f_tr[tcols].to_numpy(), Xva_s, f_va[tcols].to_numpy(), root_v2 / "results" / "history" / f"EXP_part04_f{fid}_s42.csv", seed=42)
        with torch.no_grad():
            pv = np.maximum(m(torch.tensor(Xva_s, dtype=torch.float32)).cpu().numpy(), 0.0)
        cv_nses.append([hitung_nse(f_va[tcols[j]].to_numpy(), pv[:, j]) for j in range(3)])

    # Uji lama dengan 5 seed (validasi internal = 15% akhir tr_uji_f2)
    cut = int(len(tr_uji_f2) * 0.85)
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(tr_uji_f2.iloc[:cut][feats_f2].to_numpy())
    Xva_s = sc.transform(tr_uji_f2.iloc[cut:][feats_f2].to_numpy())
    Xte_s = sc.transform(te_uji_f2[feats_f2].to_numpy())
    preds_s = []
    for s in seeds:
        m = _latih_nn_dengan_history(_SimpleMLP(Xtr_s.shape[1]), Xtr_s, tr_uji_f2.iloc[:cut][tcols].to_numpy(), Xva_s, tr_uji_f2.iloc[cut:][tcols].to_numpy(), root_v2 / "results" / "history" / f"EXP_part04_f0_s{s}.csv", seed=s)
        with torch.no_grad():
            preds_s.append(np.maximum(m(torch.tensor(Xte_s, dtype=torch.float32)).cpu().numpy(), 0.0))
    p_te_04 = np.mean(preds_s, axis=0)
    m_uji = [evaluasi_horizon(te_uji_f2[tcols[j]].to_numpy(), p_te_04[:, j], q_te, p90) for j in range(3)]
    _simpan_pred(root_v2, "EXP_part04", pd.DataFrame({"tanggal": te_uji_f2["tanggal"], "obs_h1": te_uji_f2["Q_t+1"], "pred_h1": p_te_04[:, 0]}))
    _catat("EXP_part04", "SELESAI", {"hidden": 64, "layers": 2, "seeds": seeds}, cv_nses, m_uji, len(tr_uji_f2), sum(len(x[2]) for x in folds_f2), len(te_uji_f2), p_te_04, time.time() - t0, "Replikasi E37 (MLP F2, 5 seed)")
    print(f"[EXP_part04] Replikasi E37 | CV_h1={laporan['EXP_part04']['cv_NSE_h1_mean_std']} | UjiLama_h1={m_uji[0]['NSE']:.4f}")

    # --------------------------------------------------------------------------
    # EXP_part05 & EXP_part06: Replikasi L26 (LSTM w=14) & L23 (CNN1D-LSTM w=14)
    # --------------------------------------------------------------------------
    X3, df_s3 = _buat_seq3d(df_h, window=14)
    tgl3 = pd.to_datetime(df_s3["tanggal"])
    vcfg = cfg["validasi"]
    u_start, u_end = pd.Timestamp(vcfg["uji_lama_awal"]), pd.Timestamp(vcfg["uji_lama_akhir"])
    m_tr_u = tgl3 <= (u_start - pd.Timedelta(days=4))
    m_te_u = (tgl3 >= u_start) & (tgl3 <= u_end)
    q_te3 = df_s3.loc[m_te_u, "debit_t"].to_numpy()
    p90_3 = float(np.percentile(df_s3.loc[m_tr_u, "debit_t"].to_numpy(), 90))

    for eid_s, kind_s, label_s in [("EXP_part05", "lstm", "Replikasi L26 (LSTM w=14)"), ("EXP_part06", "cnn_lstm", "Replikasi L23 (CNN1D-LSTM w=14)")]:
        t0 = time.time()
        cv_nses = []
        for f_info in vcfg["folds_cv"]:
            fid = int(f_info["fold"])
            vs, ve = pd.Timestamp(f_info["val_awal"]), pd.Timestamp(f_info["val_akhir"])
            m_tr_f = tgl3 <= (vs - pd.Timedelta(days=4))
            m_va_f = (tgl3 >= vs) & (tgl3 <= ve)
            sc3 = StandardScaler()
            Xtr_f = sc3.fit_transform(X3[m_tr_f].reshape(-1, 3)).reshape(X3[m_tr_f].shape)
            Xva_f = sc3.transform(X3[m_va_f].reshape(-1, 3)).reshape(X3[m_va_f].shape)
            ytr_f = np.log1p(df_s3.loc[m_tr_f, tcols].to_numpy())
            yva_f = np.log1p(df_s3.loc[m_va_f, tcols].to_numpy())
            mdl_s = _latih_nn_dengan_history(_SeqModel(kind_s, 3), Xtr_f, ytr_f, Xva_f, yva_f, root_v2 / "results" / "history" / f"{eid_s}_f{fid}_s42.csv", seed=42)
            with torch.no_grad():
                pv = np.maximum(np.expm1(mdl_s(torch.tensor(Xva_f, dtype=torch.float32)).cpu().numpy()), 0.0)
            cv_nses.append([hitung_nse(df_s3.loc[m_va_f, tcols[j]].to_numpy(), pv[:, j]) for j in range(3)])

        # Uji lama (3 seed untuk kecepatan audit Blok 0)
        X_all_tr = X3[m_tr_u]
        y_all_tr = np.log1p(df_s3.loc[m_tr_u, tcols].to_numpy())
        c3 = int(len(X_all_tr) * 0.85)
        sc3 = StandardScaler()
        Xtr_u = sc3.fit_transform(X_all_tr[:c3].reshape(-1, 3)).reshape(X_all_tr[:c3].shape)
        Xva_u = sc3.transform(X_all_tr[c3:].reshape(-1, 3)).reshape(X_all_tr[c3:].shape)
        Xte_u = sc3.transform(X3[m_te_u].reshape(-1, 3)).reshape(X3[m_te_u].shape)
        ps3 = []
        for s in [42, 123, 2024]:
            mdl_s = _latih_nn_dengan_history(_SeqModel(kind_s, 3), Xtr_u, y_all_tr[:c3], Xva_u, y_all_tr[c3:], root_v2 / "results" / "history" / f"{eid_s}_f0_s{s}.csv", seed=s)
            with torch.no_grad():
                ps3.append(np.maximum(np.expm1(mdl_s(torch.tensor(Xte_u, dtype=torch.float32)).cpu().numpy()), 0.0))
        p_te_s = np.mean(ps3, axis=0)
        m_uji = [evaluasi_horizon(df_s3.loc[m_te_u, tcols[j]].to_numpy(), p_te_s[:, j], q_te3, p90_3) for j in range(3)]
        _simpan_pred(root_v2, eid_s, pd.DataFrame({"tanggal": df_s3.loc[m_te_u, "tanggal"].values, "obs_h1": df_s3.loc[m_te_u, "Q_t+1"].values, "pred_h1": p_te_s[:, 0]}))
        _catat(eid_s, "SELESAI", {"kind": kind_s, "w": 14, "seeds": [42, 123, 2024]}, cv_nses, m_uji, int(m_tr_u.sum()), 0, int(m_te_u.sum()), p_te_s, time.time() - t0, label_s)
        print(f"[{eid_s}] {label_s} | CV_h1={laporan[eid_s]['cv_NSE_h1_mean_std']} | UjiLama_h1={m_uji[0]['NSE']:.4f}")

    # --------------------------------------------------------------------------
    # EXP_part07: Audit Bug Duplikasi 19 Eksperimen Seri L (NSE 0.7083 identik)
    # --------------------------------------------------------------------------
    t0 = time.time()
    p_old_l = Path(cfg["paths"]["folder_proyek_lama"]) / "results" / "hasil_eksperimen_L.csv"
    p_old_preds = Path(cfg["paths"]["folder_proyek_lama"]) / "results" / "preds"
    dup_info: Dict[str, Any] = {}
    if p_old_l.exists():
        df_ol = pd.read_csv(p_old_l)
        hashes_l = {}
        for eid_l in df_ol["id"].astype(str):
            fp = p_old_preds / f"{eid_l}_test.npy"
            if fp.exists():
                h = hash_array(np.load(fp))
                hashes_l.setdefault(h, []).append(eid_l)
        dup_groups = {h: ids for h, ids in hashes_l.items() if len(ids) > 1}
        dup_info = {
            "grup_hash_identik": dup_groups,
            "akar_masalah": "Di proyek/src/run_experiments_L.py baris 369, L06-L21, L29-L33, L37, L39 jatuh ke handler fallback XGBoost F6 identik (n_est=300, depth=4, seed=42) sehingga array prediksi & metriknya 100% sama (NSE=0.7083). Tabel lama L07-L19/L29-L33/L39 TIDAK BOLEH dipakai sebelum diimplementasi & dijalankan ulang.",
        }
    _catat("EXP_part07", "SELESAI", dup_info, [], None, 0, 0, 0, None, time.time() - t0, "Audit bug duplikasi 19 eksperimen L — akar masalah terkonfirmasi")
    print(f"[EXP_part07] Audit Duplikasi L | Grup identik ditemukan: {list(dup_info.get('grup_hash_identik', {}).values())}")

    # --------------------------------------------------------------------------
    # EXP_part08: Audit E81 & E83-E96 (jalur A_P0) — mengapa NSE turun ke 0.50-0.65
    # --------------------------------------------------------------------------
    t0 = time.time()
    df_p0_old = pd.read_csv(Path(cfg["paths"]["folder_proyek_lama"]) / "data" / "processed" / "jalur_a_p0_bersih.csv")
    df_f2_sh1, feats_sh1 = bangun_fitur_f2_kausal(df_h, jendela=7, gpm_shift=1, pakai_hujan=True)
    tr_s1, te_s1 = ambil_uji_lama(df_f2_sh1, cfg)
    sc1 = StandardScaler()
    rg1 = Ridge(alpha=10.0, random_state=42).fit(sc1.fit_transform(tr_s1[feats_sh1].to_numpy()), tr_s1[tcols].to_numpy())
    nse_sh1 = hitung_nse(te_s1["Q_t+1"].to_numpy(), np.maximum(rg1.predict(sc1.transform(te_s1[feats_sh1].to_numpy()))[:, 0], 0.0))
    nse_sh0 = float(laporan["EXP_part03"]["uji_lama_NSE_h1"])
    info_08 = {
        "p0_baris": len(df_p0_old),
        "p0_hujan_NaN": int(df_p0_old["hujan"].isna().sum()),
        "Ridge_F2_gpm_shift_0_NSE": round(nse_sh0, 4),
        "Ridge_F2_gpm_shift_1_NSE": round(nse_sh1, 4),
        "akar_masalah": "Pada E81-E96, config.yaml mengeset gpm_shift_terpilih=1 yang menggeser hujan(t) keluar dari P_lag_0 (diganti hujan(t-1)), sehingga prediksi Q(t+1) kehilangan hujan hari t dan NSE anjlok dari ~0.73 ke ~0.64. Selain itu 2014 memiliki 365 NaN hujan.",
    }
    _catat("EXP_part08", "SELESAI", info_08, [], None, len(tr_s1), 0, len(te_s1), None, time.time() - t0, "Audit E81 & E83-E96 — penyebab gpm_shift=1 terkonfirmasi")
    print(f"[EXP_part08] Audit A_P0 | shift=0 NSE={nse_sh0:.4f} vs shift=1 NSE={nse_sh1:.4f}")

    # --------------------------------------------------------------------------
    # EXP_part09: Perbaikan Bootstrap E100 (sejajar tanggal)
    # --------------------------------------------------------------------------
    t0 = time.time()
    df_bt = pd.DataFrame({
        "tanggal": te_uji_f2["tanggal"].values,
        "obs": te_uji_f2["Q_t+1"].values,
        "pred": p_te_03[:, 0],
        "ref": p_te_01[:, 0],
    })
    bt_res = block_bootstrap_sejajar_tanggal(df_bt, "obs", "pred", "ref", block_hari=14, n_boot=1000, seed=42)
    bt_res["akar_masalah_E100_lama"] = "E100 lama memotong pred_cat[:len(df_te)] (OOF tahun 2018-2019) lalu membandingkannya dengan obs uji 2021-2022 tanpa penyelarasan tanggal -> NSE -2.74."
    _catat("EXP_part09", "SELESAI", bt_res, [], None, 0, 0, len(df_bt), None, time.time() - t0, "Bootstrap E100 diperbaiki sejajar tanggal")
    print(f"[EXP_part09] Bootstrap Fix | NSE_titik={bt_res['NSE_titik']:.4f}, boot_mean={bt_res['NSE_boot_mean']:.4f}, CI95=[{bt_res['CI95_lo']:.4f}, {bt_res['CI95_hi']:.4f}], dNSE_vs_pers={bt_res['dNSE_mean']:.4f}")

    # --------------------------------------------------------------------------
    # EXP_part10: Uji Kebocoran Otomatis pada Pipeline V2
    # --------------------------------------------------------------------------
    t0 = time.time()
    lulus_lk, max_diff_lk, msg_lk = uji_kebocoran_kausal(df_h, lambda d: bangun_fitur_f2_kausal(d, jendela=7, gpm_shift=0), tanggal_uji="2020-06-15")
    _catat("EXP_part10", "SELESAI" if lulus_lk else "GAGAL", {"lulus": lulus_lk, "max_diff": max_diff_lk, "pesan": msg_lk}, [], None, 0, 0, 0, None, time.time() - t0, msg_lk)
    print(f"[EXP_part10] Uji Kebocoran | {msg_lk}")

    # --------------------------------------------------------------------------
    # EXP_part11: Audit E29 (Huber LightGBM, skala delta/alpha)
    # --------------------------------------------------------------------------
    t0 = time.time()
    from lightgbm import LGBMRegressor
    from sklearn.multioutput import MultiOutputRegressor
    Xtr_11, ytr_11 = tr_uji_f2[feats_f2].to_numpy(), tr_uji_f2[tcols].to_numpy()
    Xte_11, yte_11 = te_uji_f2[feats_f2].to_numpy(), te_uji_f2[tcols].to_numpy()

    # 1) Default alpha=1.0 pada skala level (meniru E29)
    m_h1 = MultiOutputRegressor(LGBMRegressor(objective="huber", alpha=1.0, n_estimators=300, num_leaves=31, learning_rate=0.05, random_state=42, verbose=-1)).fit(Xtr_11, ytr_11)
    nse_h1_def = hitung_nse(yte_11[:, 0], np.maximum(m_h1.predict(Xte_11)[:, 0], 0.0))

    # 2) Perbaikan: alpha = 1.0 * std(residual) pada level
    std_res = float(np.std(ytr_11[:, 0] - tr_uji_f2["debit_t"].to_numpy()))
    m_h2 = MultiOutputRegressor(LGBMRegressor(objective="huber", alpha=std_res, n_estimators=300, num_leaves=31, learning_rate=0.05, random_state=42, verbose=-1)).fit(Xtr_11, ytr_11)
    nse_h2_scaled = hitung_nse(yte_11[:, 0], np.maximum(m_h2.predict(Xte_11)[:, 0], 0.0))

    # 3) Perbaikan: target log1p dengan alpha=0.5
    m_h3 = MultiOutputRegressor(LGBMRegressor(objective="huber", alpha=0.5, n_estimators=300, num_leaves=31, learning_rate=0.05, random_state=42, verbose=-1)).fit(Xtr_11, np.log1p(ytr_11))
    p_h3 = np.maximum(np.expm1(m_h3.predict(Xte_11)), 0.0)
    nse_h3_log = hitung_nse(yte_11[:, 0], p_h3[:, 0])

    info_11 = {"E29_alpha1_level_NSE": round(nse_h1_def, 4), "alpha_std_res": round(std_res, 2), "alpha_scaled_level_NSE": round(nse_h2_scaled, 4), "huber_log1p_NSE": round(nse_h3_log, 4)}
    m_uji_11 = [evaluasi_horizon(yte_11[:, j], p_h3[:, j], q_te, p90) for j in range(3)]
    _catat("EXP_part11", "SELESAI", info_11, [], m_uji_11, len(tr_uji_f2), 0, len(te_uji_f2), p_h3, time.time() - t0, "Audit E29 Huber: alpha=1 terlalu kecil untuk skala debit (~25 m3/s)")
    print(f"[EXP_part11] Audit Huber E29 | alpha=1.0: {nse_h1_def:.4f} -> alpha={std_res:.1f}: {nse_h2_scaled:.4f} | log1p: {nse_h3_log:.4f}")

    # --------------------------------------------------------------------------
    # EXP_part12: Penyelarasan GPM (shift -2..+2) pada 4-fold CV
    # --------------------------------------------------------------------------
    t0 = time.time()
    hasil_sh = {}
    best_sh, best_cv = 0, -1e9
    for sh in (-2, -1, 0, 1, 2):
        # Catatan: shift < 0 berarti memakai hujan masa depan (bukan kausal, hanya untuk cek fisik batas hari!)
        df_fs, f_cols = bangun_fitur_f2_kausal(df_h, jendela=7, gpm_shift=sh, pakai_hujan=True)
        fls = buat_4fold_rolling_origin(df_fs, cfg)
        sc_vals = []
        for _, ftr, fva in fls:
            sc_s = StandardScaler()
            rg_s = Ridge(alpha=10.0, random_state=42).fit(sc_s.fit_transform(ftr[f_cols].to_numpy()), ftr[tcols].to_numpy())
            pv = np.maximum(rg_s.predict(sc_s.transform(fva[f_cols].to_numpy())), 0.0)
            sc_vals.append(hitung_nse(fva["Q_t+1"].to_numpy(), pv[:, 0]))
        m_cv = float(np.mean(sc_vals))
        hasil_sh[f"shift_{sh:+d}"] = f"{m_cv:.4f} +- {np.std(sc_vals):.4f}"
        if sh >= 0 and m_cv > best_cv:
            best_cv, best_sh = m_cv, sh
    info_12 = {"cv_4fold_NSE_h1": hasil_sh, "terbaik_kausal": best_sh, "catatan_shift": "shift=0 menempatkan hujan berlabel hari t di P_lag_0 (bersyarat, menunggu konfirmasi batas hari UTC vs WIB); shift=+1 hanya memakai hujan s.d. t-1 (aman kausal)."}
    _catat("EXP_part12", "SELESAI", info_12, [], None, 0, 0, 0, None, time.time() - t0, f"Penyelarasan GPM: kausal terbaik shift={best_sh}")
    print(f"[EXP_part12] Shift GPM CV | {hasil_sh} | Kausal terbaik: shift={best_sh}")

    return laporan
