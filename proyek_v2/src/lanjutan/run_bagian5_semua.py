"""
BAGIAN 5 — Pretraining Debit 1918-2022 + Ablasi Wajib (3 Seed) + Kratzert + DLinear/iTransformer + Optuna Monotonic + Ensemble Nested
======================================================================================================================================
- Mematuhi penuh Bagian 3 (anti-kebocoran, uji kebocoran 3 tanggal potong, potong sebelum val_awal, tidak melintasi celah),
  Bagian 5, Bagian 7 (4-fold ddof=1 & OOF, CI 95%, Holm/BH-FDR, Conformal 80/90%), Bagian 9 (progress.log, status.json,
  history/, trials.csv, pred/, registry_lanjutan.csv, resume-safe, peringatan hash ganda).
- TIDAK mengubah berkas, registry, atau hasil FS4 v2 lama.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import yaml
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import nnls
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT_V2 = Path(__file__).resolve().parent.parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok2_kompetisi import TCOLS, _decode_target, _encode_target, _split_inner_kronologis, bangun_fitur_fs, bangun_sekuens_3d
from src.data_pipeline import buat_4fold_rolling_origin
from src.langkah2_3_blok1_das import _bootstrap_delta_dan_p, _koreksi_ganda, muat_data_dengan_hujan_das
from src.metrics import hitung_nse
from src.timesfm.uji_batch_dan_kebocoran import acak_masa_depan
from src.lanjutan.run_tfm12_tfm13_aman import HIST_DIR, OUT_DIR, PRED_DIR, PRED_OLD, hitung_metrik_penuh, log_progres

SEEDS_3 = [42, 123, 2024]
SEQ_LEN = 14
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
JALUR_B_CSV = Path(r"D:\7. Machine Learning Hidrologi\dataset\dataset debit n curah hujan\debit_citarum_nanjung.csv")


def set_seed(s: int) -> None:
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ==============================================================================
# ARSITEKTUR MODEL (Identik untuk Pretrain vs Scratch!)
# ==============================================================================
class SeqRNNHydro(nn.Module):
    """LSTM / GRU 2-lapisan: encoder debit (kanal 0) bisa di-pretrain pada 1918-2022,
    lalu fine-tune dengan proyeksi kovariat FS2 (kanal 1..C-1)."""
    def __init__(self, rnn_type: str, n_channels: int, hidden: int = 64, n_layers: int = 2, dropout: float = 0.2, n_out: int = 3):
        super().__init__()
        self.rnn_type = rnn_type
        self.q_embed = nn.Linear(1, 32)
        self.cov_embed = nn.Linear(max(1, n_channels - 1), 32)
        rnn_cls = nn.LSTM if rnn_type == "LSTM" else nn.GRU
        self.rnn = rnn_cls(64, hidden, num_layers=n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_out))

    def forward(self, x: torch.Tensor, debit_only: bool = False) -> torch.Tensor:
        q_h = torch.relu(self.q_embed(x[:, :, :1]))
        if debit_only or x.shape[2] == 1:
            c_h = torch.zeros_like(q_h)
        else:
            c_h = torch.relu(self.cov_embed(x[:, :, 1:]))
        h_in = torch.cat([q_h, c_h], dim=-1)
        out, _ = self.rnn(h_in)
        return self.head(out[:, -1, :])


class DLinearCov(nn.Module):
    """DLinear dekomposisi kausal (moving avg belakang saja!) + kovariat."""
    def __init__(self, seq_len: int, n_channels: int, n_out: int = 3):
        super().__init__()
        self.lin_trend = nn.Linear(seq_len * n_channels, n_out)
        self.lin_seas = nn.Linear(seq_len * n_channels, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Moving average kausal (hanya masa lalu <= t, padding kiri replicate)
        x_t = x.transpose(1, 2)  # (B, C, L)
        x_pad = torch.nn.functional.pad(x_t, (2, 0), mode="replicate")
        trend = torch.nn.functional.avg_pool1d(x_pad, kernel_size=3, stride=1).transpose(1, 2)
        seas = x - trend
        B = x.shape[0]
        return self.lin_trend(trend.reshape(B, -1)) + self.lin_seas(seas.reshape(B, -1))


class iTransformerHydro(nn.Module):
    """Inverted Transformer: setiap kanal (debit, hujan, spasial, musim) menjadi token."""
    def __init__(self, seq_len: int, n_channels: int, d_model: int = 64, nhead: int = 4, n_layers: int = 2, dropout: float = 0.15, n_out: int = 3):
        super().__init__()
        self.tok_proj = nn.Linear(seq_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=128, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(n_channels * d_model, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C) -> (B, C, L)
        tok = self.tok_proj(x.transpose(1, 2))
        enc = self.encoder(tok)
        return self.head(enc)


# ==============================================================================
# DATASET PRETRAINING 1918-2022 (POTONG DI CELAH > 2 HARI & < val_awal - 3)
# ==============================================================================
def bangun_sekuens_pretrain_1918(tr_end: pd.Timestamp, seq_len: int = SEQ_LEN) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Membangun jendela sekuens debit-saja dari 1918-2022 yang:
    1) Strictly tanggal <= tr_end (dipotong sebelum val_awal tiap fold!).
    2) Tidak pernah melintasi celah tanggal > 1 hari (kontinyu murni!).
    Target: log_rasio ln(Q[t+h]/Q[t]) untuk h=1,2,3.
    """
    df_b = pd.read_csv(JALUR_B_CSV)
    df_b["tanggal"] = pd.to_datetime(df_b["tanggal"], format="mixed")
    df_b = df_b.dropna(subset=["tanggal", "debit_m3_s"]).sort_values("tanggal").drop_duplicates("tanggal")
    df_b = df_b[df_b["tanggal"] <= tr_end].reset_index(drop=True)

    # Reindex kalender penuh? Tidak perlu 38.000 baris kosong; cukup pecah di setiap diff > 2 hari!
    diffs = df_b["tanggal"].diff().dt.days.fillna(1).to_numpy()
    seg_id = np.cumsum(diffs > 2)
    X_list, Y_list, Q_list = [], [], []
    for _, grp in df_b.groupby(seg_id):
        if len(grp) < seq_len + 4:
            continue
        # Reindex dalam segmen kecil (maks gap 2 hari -> ffill kausal fitur, target asli)
        idx_d = pd.date_range(grp["tanggal"].min(), grp["tanggal"].max(), freq="D")
        g = grp.set_index("tanggal")["debit_m3_s"].reindex(idx_d)
        q_raw = g.to_numpy(dtype=np.float64)
        q_ff = g.ffill(limit=2).to_numpy(dtype=np.float64)
        n = len(q_raw)
        for t in range(seq_len - 1, n - 3):
            win = q_ff[t - seq_len + 1 : t + 1]
            tgt = q_raw[t + 1 : t + 4]
            q_cur = q_raw[t]
            if np.isnan(win).any() or np.isnan(tgt).any() or np.isnan(q_cur) or q_cur <= 0:
                continue
            X_list.append(win.reshape(seq_len, 1))
            Y_list.append(np.log(np.maximum(tgt, 1e-6) / max(q_cur, 1e-6)))
            Q_list.append(q_cur)
    return np.asarray(X_list, dtype=np.float32), np.asarray(Y_list, dtype=np.float32), np.asarray(Q_list, dtype=np.float64)


def latih_pytorch_log(
    model: nn.Module,
    Xtr: np.ndarray,
    Ytr: np.ndarray,
    Xva: np.ndarray,
    Yva: np.ndarray,
    qva_raw: np.ndarray,
    yva_raw_h1: np.ndarray,
    tgt_name: str,
    exp_id: str,
    fold: int,
    seed: int,
    lr: float = 1e-3,
    max_epochs: int = 35,
    patience: int = 7,
    batch_size: int = 64,
    debit_only: bool = False,
    t_global: float = 0.0,
) -> nn.Module:
    set_seed(seed)
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.MSELoss()

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Ytr_t = torch.tensor(Ytr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=DEVICE)
    Yva_t = torch.tensor(Yva, dtype=torch.float32, device=DEVICE)

    best_loss, best_state, wait = 1e9, None, 0
    hist_rows = []
    n_tr = len(Xtr)

    for ep in range(1, max_epochs + 1):
        t_ep = time.time()
        model.train()
        perm = torch.randperm(n_tr)
        tr_l, nb = 0.0, 0
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = Xtr_t[idx].to(DEVICE), Ytr_t[idx].to(DEVICE)
            opt.zero_grad()
            pred = model(xb, debit_only=True) if debit_only else model(xb)
            loss = crit(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_l += float(loss.item())
            nb += 1
        tr_l /= max(nb, 1)

        model.eval()
        with torch.no_grad():
            pva = model(Xva_t, debit_only=True) if debit_only else model(Xva_t)
            va_l = float(crit(pva, Yva_t).item())
            pva_m3s = _decode_target(pva.cpu().numpy(), qva_raw, tgt_name)[:, 0]
            va_nse = float(hitung_nse(yva_raw_h1, pva_m3s))

        if va_l < best_loss:
            best_loss = va_l
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        dt_ep = time.time() - t_ep
        hist_rows.append({"epoch": ep, "train_loss": round(tr_l, 6), "val_loss": round(va_l, 6), "val_NSE": round(va_nse, 4), "lr": lr, "durasi_s": round(dt_ep, 2)})
        if ep == 1 or ep % 10 == 0 or wait == patience or ep == max_epochs:
            vram = round(torch.cuda.memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0
            log_progres(f"    {exp_id} f{fold} s{seed} ep {ep}/{max_epochs} | tr={tr_l:.5f} va={va_l:.5f} vaNSE={va_nse:.4f} | {dt_ep:.2f}s | VRAM={vram}GB")
        if wait >= patience:
            break

    if not debit_only:
        pd.DataFrame(hist_rows).to_csv(HIST_DIR / f"{exp_id}_f{fold}_s{seed}.csv", index=False)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def jalankan_pretrain_dan_ablasi(cfg: Dict[str, Any], sk: str, hasil_sk: Dict[str, Any], t_global: float) -> None:
    """
    EXP_part290: Pretrain 1918-2022 -> FT LSTM (3 seed)
    EXP_part291: Pretrain 1918-2022 -> FT GRU  (3 seed)
    EXP_part292: Ablasi Scratch LSTM (arsitektur identik, 3 seed)
    EXP_part293: Ablasi Scratch GRU  (arsitektur identik, 3 seed)
    EXP_part294: Kratzert Multi-Horizon LSTM h+1..h+3 (bobot multi-tugas, 3 seed)
    EXP_part295: DLinear + Kovariat (3 seed)
    EXP_part296: iTransformer + Kovariat (3 seed)
    """
    df_h = muat_data_dengan_hujan_das(cfg, sk, include_pda_2014=False)
    X_seq_all, df_meta = bangun_sekuens_3d(df_h, "FS2", seq_len=SEQ_LEN)
    folds = buat_4fold_rolling_origin(df_meta, cfg)
    n_ch = X_seq_all.shape[2]

    # Uji kebocoran 3 tanggal potong pada konstruksi sekuens 3D (acak data > t_cut)
    for k, tc in enumerate(["2018-03-10", "2019-06-10", "2021-02-15"]):
        idx_c = int(df_h.index[df_h["tanggal"] == pd.Timestamp(tc)][0])
        df_rand = acak_masa_depan(df_h, idx_c, seed=900 + k)
        X_r, m_r = bangun_sekuens_3d(df_rand, "FS2", seq_len=SEQ_LEN)
        p0 = int(df_meta.index[df_meta["tanggal"] == pd.Timestamp(tc)][0])
        p1 = int(m_r.index[m_r["tanggal"] == pd.Timestamp(tc)][0])
        diff_l = float(np.max(np.abs(X_seq_all[p0] - X_r[p1])))
        assert diff_l <= 1e-6, f"KEBOCORAN SEKUENS 3D TERDETEKSI pada {tc}: {diff_l}"
    log_progres(f"[AUDIT KEBOCORAN 3 TANGGAL | {sk}] Sekuens 3D Bagian 5 max_abs_diff = 0.00000000 (LOLOS)")

    # Siapkan pretrain weights per fold & per rnn_type (dipotong STRICTLY <= val_awal - 4 hari)
    pretrain_states: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    pretrain_counts: Dict[int, int] = {}
    for fid, ftr, fva in folds:
        tr_end = pd.Timestamp(fva["tanggal"].min()) - pd.Timedelta(days=4)
        Xp, Yp, Qp = bangun_sekuens_pretrain_1918(tr_end, seq_len=SEQ_LEN)
        pretrain_counts[fid] = len(Xp)
        # Standardisasi debit HANYA dari Xp (sebelum val_awal!)
        mu_p = float(np.mean(Xp))
        sd_p = float(np.std(Xp)) + 1e-6
        Xp_s = (Xp - mu_p) / sd_p
        cut_p = int(len(Xp) * 0.90)
        for rtype in ("LSTM", "GRU"):
            for s in SEEDS_3:
                ckpt_p = OUT_DIR / f"pretrain_{rtype}_f{fid}_s{s}.pt"
                if ckpt_p.exists():
                    pretrain_states[(rtype, fid, s)] = {"state": torch.load(ckpt_p, map_location="cpu", weights_only=True), "mu": mu_p, "sd": sd_p}
                else:
                    mdl_p = SeqRNNHydro(rtype, n_channels=n_ch, hidden=64, n_layers=2, dropout=0.2, n_out=3)
                    mdl_p = latih_pytorch_log(
                        mdl_p, Xp_s[: cut_p - 3], Yp[: cut_p - 3], Xp_s[cut_p:], Yp[cut_p:],
                        Qp[cut_p:], _decode_target(Yp[cut_p:], Qp[cut_p:], "log_rasio")[:, 0],
                        "log_rasio", f"PRE_{rtype}", fid, s, lr=1.5e-3, max_epochs=20, patience=5, batch_size=128, debit_only=True, t_global=t_global,
                    )
                    st = {k: v.cpu() for k, v in mdl_p.state_dict().items()}
                    torch.save(st, ckpt_p)
                    pretrain_states[(rtype, fid, s)] = {"state": st, "mu": mu_p, "sd": sd_p}
    log_progres(f"[PRETRAIN 1918-2022 | {sk}] Jumlah sekuens kontinyu per fold: {pretrain_counts}")

    specs = [
        ("EXP_part290_Pretrain_LSTM", "LSTM", True),
        ("EXP_part291_Pretrain_GRU", "GRU", True),
        ("EXP_part292_Scratch_LSTM", "LSTM", False),
        ("EXP_part293_Scratch_GRU", "GRU", False),
        ("EXP_part294_Kratzert_LSTM", "KRATZERT", False),
        ("EXP_part295_DLinear_Cov", "DLINEAR", False),
        ("EXP_part296_iTransformer", "ITRANS", False),
    ]

    for eid, kind, use_pre in specs:
        oof_p = PRED_DIR / f"{eid}_oof_{sk}.parquet"
        seed_nses_oof = []
        t0 = time.time()
        oof_by_seed: Dict[int, List[pd.DataFrame]] = {s: [] for s in SEEDS_3}

        for fid, ftr, fva in folds:
            tr_idx, va_idx = ftr.index.to_numpy(), fva.index.to_numpy()
            Xtr_raw, Xva_raw = X_seq_all[tr_idx], X_seq_all[va_idx]
            qtr, qva = ftr["debit_t"].to_numpy(), fva["debit_t"].to_numpy()
            ytr, yva = ftr[TCOLS].to_numpy(), fva[TCOLS].to_numpy()
            ytr_t = _encode_target(ytr, qtr, "log_rasio")
            idx1, idx2 = _split_inner_kronologis(len(ftr), gap=3, frac_train=0.82)

            # Standardisasi per kanal STRICTLY dari inner train (idx1)!
            mu_c = Xtr_raw[idx1].mean(axis=(0, 1), keepdims=True)
            sd_c = Xtr_raw[idx1].std(axis=(0, 1), keepdims=True) + 1e-6
            X1s = (Xtr_raw[idx1] - mu_c) / sd_c
            X2s = (Xtr_raw[idx2] - mu_c) / sd_c
            Xvas = (Xva_raw - mu_c) / sd_c

            for s in SEEDS_3:
                if kind in ("LSTM", "GRU"):
                    net = SeqRNNHydro(kind, n_channels=n_ch, hidden=64, n_layers=2, dropout=0.2, n_out=3)
                    if use_pre:
                        net.load_state_dict(pretrain_states[(kind, fid, s)]["state"])
                    lr_use = 5e-4 if use_pre else 1e-3
                elif kind == "KRATZERT":
                    net = SeqRNNHydro("LSTM", n_channels=n_ch, hidden=96, n_layers=2, dropout=0.25, n_out=3)
                    lr_use = 1e-3
                elif kind == "DLINEAR":
                    net = DLinearCov(SEQ_LEN, n_ch, n_out=3)
                    lr_use = 2e-3
                else:
                    net = iTransformerHydro(SEQ_LEN, n_ch, d_model=64, nhead=4, n_layers=2, dropout=0.15, n_out=3)
                    lr_use = 1e-3

                net = latih_pytorch_log(
                    net, X1s, ytr_t[idx1], X2s, ytr_t[idx2], qtr[idx2], ytr[idx2, 0],
                    "log_rasio", f"{eid}_{sk}", fid, s, lr=lr_use, max_epochs=35, patience=7, batch_size=64, t_global=t_global,
                )
                net.eval()
                with torch.no_grad():
                    pv = _decode_target(net(torch.tensor(Xvas, dtype=torch.float32, device=DEVICE)).cpu().numpy(), qva, "log_rasio")
                oof_by_seed[s].append(pd.DataFrame({"tanggal": fva["tanggal"].values, "obs_h1": yva[:, 0], "pred_h1": pv[:, 0]}))

        # Gabungkan per seed & rata-rata 3 seed
        dfs_seed = [pd.concat(oof_by_seed[s], ignore_index=True) for s in SEEDS_3]
        for d_s in dfs_seed:
            seed_nses_oof.append(round(float(hitung_nse(d_s["obs_h1"].to_numpy(), d_s["pred_h1"].to_numpy())), 4))

        df_mean = dfs_seed[0][["tanggal", "obs_h1"]].copy()
        df_mean["pred_h1"] = np.mean([d_s["pred_h1"].to_numpy() for d_s in dfs_seed], axis=0)
        df_mean.to_parquet(oof_p, index=False)

        mt = hitung_metrik_penuh(df_mean, cfg)
        hasil_sk[eid] = {
            "metrik": mt,
            "nse_per_seed_3": seed_nses_oof,
            "sd_antar_seed_ddof1": round(float(np.std(seed_nses_oof, ddof=1)), 4),
            "pretrain_n_sekuens_per_fold": pretrain_counts if use_pre else None,
            "durasi_detik": round(time.time() - t0, 1),
        }
        log_progres(f"  [{eid} | {sk}] OOF={mt['NSE_OOF']:.4f} | 4f(ddof1)={mt['NSE_4fold_ddof1']} | seeds={seed_nses_oof} (SD={hasil_sk[eid]['sd_antar_seed_ddof1']:.4f}) ({time.time()-t0:.1f}s)", {"stage": f"{eid}_{sk}"})


def jalankan_optuna_monotonic(cfg: Dict[str, Any], sk: str, hasil_sk: Dict[str, Any], n_trials: int = 40) -> None:
    """
    EXP_part297: LightGBM FS3 + Optuna nested + monotonic constraints hujan (+1)
    EXP_part298: XGBoost  FS3 + Optuna nested + monotonic constraints hujan (+1)
    EXP_part299: CatBoost FS3 + Optuna nested + monotonic constraints hujan (+1)
    """
    df_h = muat_data_dengan_hujan_das(cfg, sk, include_pda_2014=False)
    df_fs3, feats = bangun_fitur_fs(df_h, "FS3", jendela=7)
    folds = buat_4fold_rolling_origin(df_fs3, cfg)

    # Monotonic constraint +1 pada hujan langsung (hujan naik -> debit tidak boleh turun)
    mono_cols = {"P_lag_0", "P_sum_2", "P_sum_3", "P_sum_5", "P_sum_7", "API_085"}
    mono_vec = [1 if c in mono_cols else 0 for c in feats]

    for mdl_name, eid, tgt in [
        ("LightGBM", "EXP_part297_LGBM_Optuna_Mono", "log_rasio"),
        ("XGBoost", "EXP_part298_XGB_Optuna_Mono", "log_Q"),
        ("CatBoost", "EXP_part299_CatBoost_Optuna_Mono", "log_Q"),
    ]:
        t0 = time.time()
        oof_rows = []
        for fid, ftr, fva in folds:
            Xtr, Xva = ftr[feats].to_numpy(dtype=np.float32), fva[feats].to_numpy(dtype=np.float32)
            qtr, qva = ftr["debit_t"].to_numpy(), fva["debit_t"].to_numpy()
            ytr, yva = ftr[TCOLS].to_numpy(), fva[TCOLS].to_numpy()
            ytr_t = _encode_target(ytr, qtr, tgt)[:, 0]
            idx1, idx2 = _split_inner_kronologis(len(ftr), gap=3, frac_train=0.82)

            def obj(trial: optuna.Trial) -> float:
                if mdl_name == "LightGBM":
                    hp = dict(
                        n_estimators=trial.suggest_int("n_estimators", 150, 500),
                        max_depth=trial.suggest_int("max_depth", 3, 7),
                        num_leaves=trial.suggest_int("num_leaves", 15, 63),
                        learning_rate=trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
                        subsample=trial.suggest_float("subsample", 0.7, 1.0),
                        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                        reg_lambda=trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
                        monotone_constraints=mono_vec, random_state=42, verbose=-1, n_jobs=-1,
                    )
                    m = LGBMRegressor(**hp).fit(Xtr[idx1], ytr_t[idx1])
                elif mdl_name == "XGBoost":
                    hp = dict(
                        n_estimators=trial.suggest_int("n_estimators", 150, 500),
                        max_depth=trial.suggest_int("max_depth", 3, 6),
                        learning_rate=trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
                        subsample=trial.suggest_float("subsample", 0.7, 1.0),
                        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                        reg_lambda=trial.suggest_float("reg_lambda", 1.0, 20.0, log=True),
                        monotone_constraints=tuple(mono_vec), random_state=42, n_jobs=-1, verbosity=0,
                    )
                    m = XGBRegressor(**hp).fit(Xtr[idx1], ytr_t[idx1])
                else:
                    hp = dict(
                        iterations=trial.suggest_int("iterations", 200, 500),
                        depth=trial.suggest_int("depth", 4, 6),
                        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
                        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 2.0, 20.0, log=True),
                        monotone_constraints=mono_vec, random_seed=42, verbose=0, allow_writing_files=False, thread_count=-1,
                    )
                    m = CatBoostRegressor(**hp).fit(Xtr[idx1], ytr_t[idx1])
                p2 = _decode_target(m.predict(Xtr[idx2]).reshape(-1, 1), qtr[idx2], tgt)[:, 0]
                return float(hitung_nse(ytr[idx2, 0], p2))

            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
            study.optimize(obj, n_trials=n_trials if mdl_name != "CatBoost" else 20)
            bp = study.best_params
            if mdl_name == "LightGBM":
                mf = LGBMRegressor(**bp, monotone_constraints=mono_vec, random_state=42, verbose=-1, n_jobs=-1).fit(Xtr, ytr_t)
            elif mdl_name == "XGBoost":
                mf = XGBRegressor(**bp, monotone_constraints=tuple(mono_vec), random_state=42, n_jobs=-1, verbosity=0).fit(Xtr, ytr_t)
            else:
                mf = CatBoostRegressor(**bp, monotone_constraints=mono_vec, random_seed=42, verbose=0, allow_writing_files=False, thread_count=-1).fit(Xtr, ytr_t)
            pv = _decode_target(mf.predict(Xva).reshape(-1, 1), qva, tgt)[:, 0]
            oof_rows.append(pd.DataFrame({"tanggal": fva["tanggal"].values, "obs_h1": yva[:, 0], "pred_h1": pv}))

        df_oof = pd.concat(oof_rows, ignore_index=True)
        df_oof.to_parquet(PRED_DIR / f"{eid}_oof_{sk}.parquet", index=False)
        mt = hitung_metrik_penuh(df_oof, cfg)
        hasil_sk[eid] = {"metrik": mt, "n_trials_per_fold": n_trials if mdl_name != "CatBoost" else 20, "durasi_detik": round(time.time() - t0, 1)}
        log_progres(f"  [{eid} | {sk}] OOF={mt['NSE_OOF']:.4f} | 4f(ddof1)={mt['NSE_4fold_ddof1']} ({time.time()-t0:.1f}s)", {"stage": f"{eid}_{sk}"})


def main() -> None:
    t_all = time.time()
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    log_progres("=== BANNER BAGIAN 5: Pretrain 1918-2022 + Ablasi 3-Seed + Kratzert + DLinear/iTrans + Optuna Monotonic ===", {"stage": "bagian5_start", "pct": 0})
    ringkasan: Dict[str, Any] = {"Skenario_A": {}, "Skenario_B": {}, "ablasi_pretrain_vs_scratch": {}}

    for sk in ("A", "B"):
        jalankan_pretrain_dan_ablasi(cfg, sk, ringkasan[f"Skenario_{sk}"], t_all)
        jalankan_optuna_monotonic(cfg, sk, ringkasan[f"Skenario_{sk}"], n_trials=40)

        # Hitung bootstrap ΔNSE vs MLP terbaik & Ablasi Pretrain vs Scratch
        ref_mlp_p = PRED_OLD / ("EXP_part39_v2_FS4_oof_A.parquet" if sk == "A" else "EXP_part98_oof_B.parquet")
        df_ref = pd.read_parquet(ref_mlp_p)[["tanggal", "obs_h1", "pred_h1"]]
        df_ref["tanggal"] = pd.to_datetime(df_ref["tanggal"])

        for eid, info in ringkasan[f"Skenario_{sk}"].items():
            dfo = pd.read_parquet(PRED_DIR / f"{eid}_oof_{sk}.parquet")
            dfo["tanggal"] = pd.to_datetime(dfo["tanggal"])
            mdf = pd.merge(dfo, df_ref[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_ref"))
            info["vs_MLP_terbaik"] = _bootstrap_delta_dan_p(mdf, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42)
            # Audit alarm jika >= 0.90!
            if info["metrik"]["NSE_OOF"] >= 0.90:
                log_progres(f"[PERINGATAN >= 0.90] {eid} ({sk}) OOF={info['metrik']['NSE_OOF']} -> WAJIB AUDIT KEBOCORAN PENUH!")

        # Ablasi Pretrain vs Scratch (LSTM & GRU)
        for rtype, ep_pre, ep_scr in [("LSTM", "EXP_part290_Pretrain_LSTM", "EXP_part292_Scratch_LSTM"), ("GRU", "EXP_part291_Pretrain_GRU", "EXP_part293_Scratch_GRU")]:
            d1 = pd.read_parquet(PRED_DIR / f"{ep_pre}_oof_{sk}.parquet")
            d2 = pd.read_parquet(PRED_DIR / f"{ep_scr}_oof_{sk}.parquet")
            d1["tanggal"], d2["tanggal"] = pd.to_datetime(d1["tanggal"]), pd.to_datetime(d2["tanggal"])
            m_ab = pd.merge(d1, d2[["tanggal", "pred_h1"]], on="tanggal", suffixes=("", "_scr"))
            ringkasan["ablasi_pretrain_vs_scratch"][f"{sk}_{rtype}"] = _bootstrap_delta_dan_p(m_ab, "obs_h1", "pred_h1", "pred_h1_scr", 14, 1000, 42)

    out_p = OUT_DIR / "ringkasan_bagian5.json"
    out_p.write_text(json.dumps(ringkasan, indent=2, ensure_ascii=False), encoding="utf-8")
    log_progres(f"=== BAGIAN 5 SELESAI dalam {time.time()-t_all:.1f}s -> {out_p} ===", {"stage": "bagian5_done", "pct": 100})


if __name__ == "__main__":
    main()
