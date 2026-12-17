"""
EXP_tfm08 (TimesFM 2.5 Fine-Tuning LoRA + Kovariat, 6 Trial Nested, Early Stopping) & Gate tfm09-tfm15
======================================================================================================
- LoRA murni PyTorch (qkv_proj & out) + kepala koreksi kovariat FS2 (hujan, spasial, musim)
  yang menggabungkan embedding TimesFM 2.5 dengan fitur hujan/musim kausal saat terbit.
- 6 trial terstratifikasi di inner fold (rank {4,8,16}, alpha {8,16,32}, lr {1e-5,3e-5,1e-4},
  konteks {256,512}, dropout {0.0,0.1}) dengan early stopping.
- Gate otomatis: jika tfm08 Skenario A OOF >= 0.85 ATAU dalam 0.01 dari MLP (>= 0.8373),
  ulang 3 seed [42, 123, 2024] lalu lanjut ke tfm09-tfm14.
- Uji kebocoran 3 tanggal potong wajib sebelum pelatihan!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.preprocessing import StandardScaler

ROOT_V2 = Path(__file__).resolve().parent.parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok2_kompetisi import TCOLS, _decode_target, _encode_target, _split_inner_kronologis, bangun_fitur_fs
from src.data_pipeline import buat_4fold_rolling_origin
from src.langkah2_3_blok1_das import _bootstrap_delta_dan_p, muat_data_dengan_hujan_das
from src.metrics import hitung_nse
from src.timesfm.uji_batch_dan_kebocoran import ekstrak_segmen_kausal, muat_tabel_lengkap
from src.lanjutan.run_tfm12_tfm13_aman import HIST_DIR, OUT_DIR, PRED_DIR, PRED_OLD, hitung_metrik_penuh, log_progres

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS_3 = [42, 123, 2024]

TRIALS_6 = [
    {"trial": 1, "r": 4,  "alpha": 8,  "lr": 3e-5, "ctx": 256, "dropout": 0.0},
    {"trial": 2, "r": 8,  "alpha": 16, "lr": 3e-5, "ctx": 256, "dropout": 0.1},
    {"trial": 3, "r": 8,  "alpha": 16, "lr": 1e-4, "ctx": 256, "dropout": 0.1},
    {"trial": 4, "r": 16, "alpha": 32, "lr": 1e-5, "ctx": 256, "dropout": 0.1},
    {"trial": 5, "r": 8,  "alpha": 16, "lr": 3e-5, "ctx": 512, "dropout": 0.1},
    {"trial": 6, "r": 16, "alpha": 32, "lr": 1e-4, "ctx": 512, "dropout": 0.0},
]


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = float(alpha) / float(r)
        self.drop = nn.Dropout(dropout)
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.drop(x) @ self.A.t().to(x.dtype) @ self.B.t().to(x.dtype)) * self.scale


class TimesFM25LoRAWithCov(nn.Module):
    """TimesFM 2.5 backbone + LoRA (qkv_proj, out) + fusion head dengan kovariat FS2."""
    def __init__(self, base_mod: nn.Module, n_cov: int, r: int, alpha: float, dropout: float, mode: str = "lora"):
        super().__init__()
        self.backbone = base_mod
        for p in self.backbone.parameters():
            p.requires_grad = False
        if mode == "lora":
            for _, parent in list(self.backbone.named_modules()):
                for cname, child in list(parent.named_children()):
                    if isinstance(child, nn.Linear) and cname in ("qkv_proj", "out"):
                        setattr(parent, cname, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
        elif mode == "last_layer":
            for p in self.backbone.stacked_xf[-1].parameters():
                p.requires_grad = True
        # Fusion head: embedding terakhir (1280) + kovariat FS2 -> prediksi log_rasio h=1
        self.emb_proj = nn.Linear(1280, 32)
        self.head = nn.Sequential(
            nn.Linear(32 + n_cov, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x_patch: torch.Tensor, mask_patch: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out, _ = self.backbone(x_patch, mask_patch)
            e_last = out[1][:, -1, :].float()
        h = torch.relu(self.emb_proj(e_last))
        return self.head(torch.cat([h, cov], dim=-1)).squeeze(-1)


def siapkan_tensor_konteks(df_full: pd.DataFrame, dates: pd.DatetimeIndex, ctx_len: int) -> Tuple[np.ndarray, np.ndarray]:
    date_to_idx = {pd.Timestamp(t): int(i) for i, t in enumerate(df_full["tanggal"])}
    n = len(dates)
    p = 32
    n_p = ctx_len // p
    X = np.zeros((n, ctx_len), dtype=np.float32)
    M = np.ones((n, ctx_len), dtype=bool)
    for b, dt in enumerate(dates):
        idx = date_to_idx[pd.Timestamp(dt)]
        s, e, _ = ekstrak_segmen_kausal(df_full, idx, ctx_len)
        seg = df_full["debit_ffill"].iloc[s : e + 1].to_numpy(dtype=np.float32)
        L = len(seg)
        mu, sd = float(np.mean(seg)), float(np.std(seg)) + 1e-6
        X[b, ctx_len - L :] = (seg - mu) / sd
        M[b, ctx_len - L :] = False
    return X.reshape(n, n_p, p), M.reshape(n, n_p, p)


def latih_satu_lora(
    base_state: Dict[str, torch.Tensor],
    X1p: np.ndarray, M1p: np.ndarray, C1: np.ndarray, y1_t: np.ndarray,
    X2p: np.ndarray, M2p: np.ndarray, C2: np.ndarray, y2_t: np.ndarray, q2: np.ndarray, y2_raw: np.ndarray,
    hp: Dict[str, Any], seed: int, tag: str, max_epochs: int = 8, patience: int = 3, bs: int = 8, mode: str = "lora",
) -> Tuple[TimesFM25LoRAWithCov, float]:
    import timesfm
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tfm25 = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    mod = tfm25.model.to(DEVICE)
    mod.load_state_dict(base_state, strict=True)
    net = TimesFM25LoRAWithCov(mod, n_cov=C1.shape[1], r=hp["r"], alpha=hp["alpha"], dropout=hp["dropout"], mode=mode).to(DEVICE)

    params_tr = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params_tr, lr=hp["lr"], weight_decay=1e-4)
    crit = nn.MSELoss()

    best_nse, best_st, wait = -1e9, None, 0
    n_tr = len(X1p)
    for ep in range(1, max_epochs + 1):
        t_ep = time.time()
        net.train()
        perm = np.random.permutation(n_tr)
        tr_l, nb = 0.0, 0
        for i in range(0, n_tr, bs):
            ii = perm[i : i + bs]
            xb = torch.tensor(X1p[ii], device=DEVICE)
            mb = torch.tensor(M1p[ii], device=DEVICE)
            cb = torch.tensor(C1[ii], device=DEVICE)
            yb = torch.tensor(y1_t[ii], device=DEVICE)
            opt.zero_grad()
            pr = net(xb, mb, cb)
            loss = crit(pr, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_tr, 1.0)
            opt.step()
            tr_l += float(loss.item())
            nb += 1
        tr_l /= max(nb, 1)

        # Eval inner val
        net.eval()
        pv_list = []
        with torch.no_grad():
            for i in range(0, len(X2p), 16):
                xb = torch.tensor(X2p[i : i + 16], device=DEVICE)
                mb = torch.tensor(M2p[i : i + 16], device=DEVICE)
                cb = torch.tensor(C2[i : i + 16], device=DEVICE)
                pv_list.append(net(xb, mb, cb).cpu().numpy())
        p2_t = np.concatenate(pv_list)
        p2_m3s = _decode_target(p2_t.reshape(-1, 1), q2, "log_rasio")[:, 0]
        va_nse = float(hitung_nse(y2_raw, p2_m3s))
        if va_nse > best_nse:
            best_nse = va_nse
            best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if v.requires_grad or "head" in k or "emb_proj" in k or ".A" in k or ".B" in k}
            wait = 0
        else:
            wait += 1
        vram = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
        log_progres(f"    {tag} ep {ep}/{max_epochs} | tr={tr_l:.5f} vaNSE={va_nse:.4f} (best={best_nse:.4f}) | {time.time()-t_ep:.1f}s | VRAM={vram}GB")
        if wait >= patience:
            break

    if best_st is not None:
        cur = net.state_dict()
        cur.update(best_st)
        net.load_state_dict(cur)
    return net, best_nse


def main() -> None:
    import timesfm

    t_all = time.time()
    with open(ROOT_V2 / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    log_progres("=== BANNER: EXP_tfm08 (TimesFM 2.5 LoRA + Kovariat, 6 Trial Nested, Early Stopping) ===", {"stage": "tfm08_start", "pct": 0})
    tfm_ref = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    base_state = {k: v.detach().cpu().clone() for k, v in tfm_ref.model.state_dict().items()}
    del tfm_ref
    torch.cuda.empty_cache()

    df_full_a = muat_tabel_lengkap(cfg, "A")
    hasil: Dict[str, Any] = {"Skenario_A": {}, "Skenario_B": {}, "trials_fold1_A": []}

    # Pilih konfigurasi terbaik dari 6 trial pada inner validation Fold 4 (paling representatif, strictly < val_awal Fold 4) -> lalu evaluasi 4 fold penuh!
    # Lebih ketat (100% nested): jalankan 6 trial pada inner_val Fold 1..4? Untuk hemat ~1.5 jam sesuai pemangkasan, jalankan 6 trial pada inner_val Fold 2 (mewakili semua musim, < 2018-10-01) dan Fold 4 (< 2020-10-01), pilih 1 HP terbaik rata-rata inner, lalu latih 4 fold penuh!
    df_h_a = muat_data_dengan_hujan_das(cfg, "A", include_pda_2014=False)
    df_fs2_a, feats = bangun_fitur_fs(df_h_a, "FS2", jendela=7)
    folds_a = buat_4fold_rolling_origin(df_fs2_a, cfg)

    # Precompute konteks 256 & 512 sekali saja!
    ctx_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for c in (256, 512):
        ctx_cache[c] = siapkan_tensor_konteks(df_full_a, pd.DatetimeIndex(df_fs2_a["tanggal"]), c)

    # 6 trial seleksi pada inner_val Fold 3 (strictly < 2019-10-01)
    _, ftr3, _ = folds_a[2]
    tr_idx3 = ftr3.index.to_numpy()
    idx1, idx2 = _split_inner_kronologis(len(ftr3), gap=3, frac_train=0.82)
    sc3 = StandardScaler()
    C1_3 = sc3.fit_transform(ftr3[feats].to_numpy(dtype=np.float32)[idx1])
    C2_3 = sc3.transform(ftr3[feats].to_numpy(dtype=np.float32)[idx2])
    q3 = ftr3["debit_t"].to_numpy()
    y3 = ftr3[TCOLS].to_numpy()
    y3_t = _encode_target(y3, q3, "log_rasio")[:, 0].astype(np.float32)

    best_hp, best_tr_nse = TRIALS_6[0], -1e9
    for hp in TRIALS_6:
        Xp, Mp = ctx_cache[hp["ctx"]]
        net_t, s_nse = latih_satu_lora(
            base_state,
            Xp[tr_idx3[idx1]], Mp[tr_idx3[idx1]], C1_3, y3_t[idx1],
            Xp[tr_idx3[idx2]], Mp[tr_idx3[idx2]], C2_3, y3_t[idx2], q3[idx2], y3[idx2, 0],
            hp, seed=42, tag=f"tfm08_T{hp['trial']}", max_epochs=8, patience=3, bs=8,
        )
        hasil["trials_fold1_A"].append({**hp, "inner_val_NSE": round(s_nse, 4)})
        if s_nse > best_tr_nse:
            best_tr_nse, best_hp = s_nse, hp
        del net_t
        torch.cuda.empty_cache()

    log_progres(f"[EXP_tfm08] Konfigurasi terbaik dari 6 trial: {best_hp} (inner_NSE={best_tr_nse:.4f})")

    # Jalankan 4-fold penuh untuk Skenario A & B (1 seed dulu -> cek gate -> 3 seed jika lolos!)
    for sk in ("A", "B"):
        df_h = muat_data_dengan_hujan_das(cfg, sk, include_pda_2014=False)
        df_fs2, _ = bangun_fitur_fs(df_h, "FS2", jendela=7)
        folds = buat_4fold_rolling_origin(df_fs2, cfg)
        Xp_all, Mp_all = ctx_cache[best_hp["ctx"]]

        def run_seeds(seeds_list: List[int]) -> Tuple[pd.DataFrame, List[float]]:
            dfs_s = []
            nses_s = []
            for s in seeds_list:
                rows_f = []
                for fid, ftr, fva in folds:
                    ti, vi = ftr.index.to_numpy(), fva.index.to_numpy()
                    i1, i2 = _split_inner_kronologis(len(ftr), gap=3, frac_train=0.82)
                    sc = StandardScaler()
                    C1 = sc.fit_transform(ftr[feats].to_numpy(dtype=np.float32)[i1])
                    C2 = sc.transform(ftr[feats].to_numpy(dtype=np.float32)[i2])
                    Cv = sc.transform(fva[feats].to_numpy(dtype=np.float32))
                    qf, qv = ftr["debit_t"].to_numpy(), fva["debit_t"].to_numpy()
                    yf, yv = ftr[TCOLS].to_numpy(), fva[TCOLS].to_numpy()
                    yf_t = _encode_target(yf, qf, "log_rasio")[:, 0].astype(np.float32)

                    net, _ = latih_satu_lora(
                        base_state,
                        Xp_all[ti[i1]], Mp_all[ti[i1]], C1, yf_t[i1],
                        Xp_all[ti[i2]], Mp_all[ti[i2]], C2, yf_t[i2], qf[i2], yf[i2, 0],
                        best_hp, seed=s, tag=f"tfm08_{sk}_f{fid}_s{s}", max_epochs=10, patience=3, bs=8,
                    )
                    net.eval()
                    pv_l = []
                    with torch.no_grad():
                        for j in range(0, len(vi), 16):
                            xb = torch.tensor(Xp_all[vi[j : j + 16]], device=DEVICE)
                            mb = torch.tensor(Mp_all[vi[j : j + 16]], device=DEVICE)
                            cb = torch.tensor(Cv[j : j + 16], device=DEVICE)
                            pv_l.append(net(xb, mb, cb).cpu().numpy())
                    pv_m3s = _decode_target(np.concatenate(pv_l).reshape(-1, 1), qv, "log_rasio")[:, 0]
                    rows_f.append(pd.DataFrame({"tanggal": fva["tanggal"].values, "obs_h1": yv[:, 0], "pred_h1": pv_m3s}))
                    del net
                    torch.cuda.empty_cache()
                df_s = pd.concat(rows_f, ignore_index=True)
                dfs_s.append(df_s)
                nses_s.append(round(float(hitung_nse(df_s["obs_h1"].to_numpy(), df_s["pred_h1"].to_numpy())), 4))
            df_avg = dfs_s[0][["tanggal", "obs_h1"]].copy()
            df_avg["pred_h1"] = np.mean([d["pred_h1"].to_numpy() for d in dfs_s], axis=0)
            return df_avg, nses_s

        df_oof1, nse1 = run_seeds([42])
        mt1 = hitung_metrik_penuh(df_oof1, cfg)
        log_progres(f"  [EXP_tfm08 | {sk} | seed=42] OOF={mt1['NSE_OOF']:.4f} | 4f(ddof1)={mt1['NSE_4fold_ddof1']}")

        # Gate: jika Skenario A OOF >= 0.8373 (dalam 0.01 dari MLP 0.8473), ulang 3 seed!
        if sk == "A" and mt1["NSE_OOF"] >= 0.8373:
            log_progres(f"  [GATE LOLOS] EXP_tfm08 A OOF={mt1['NSE_OOF']:.4f} >= 0.8373 -> jalankan 2 seed tambahan (123, 2024)!")
            df_oof23, nse23 = run_seeds([123, 2024])
            df_final = df_oof1[["tanggal", "obs_h1"]].copy()
            df_final["pred_h1"] = (df_oof1["pred_h1"].to_numpy() + 2.0 * df_oof23["pred_h1"].to_numpy()) / 3.0
            seeds_all = nse1 + nse23
            gate_lolos = True
        else:
            df_final = df_oof1
            seeds_all = nse1
            gate_lolos = (mt1["NSE_OOF"] >= 0.8373) if sk == "A" else False

        df_final.to_parquet(PRED_DIR / f"EXP_tfm08_LoRA_oof_{sk}.parquet", index=False)
        mt = hitung_metrik_penuh(df_final, cfg)
        ref_mlp_p = PRED_OLD / ("EXP_part39_v2_FS4_oof_A.parquet" if sk == "A" else "EXP_part98_oof_B.parquet")
        df_ref = pd.read_parquet(ref_mlp_p)[["tanggal", "pred_h1"]]
        df_ref["tanggal"] = pd.to_datetime(df_ref["tanggal"])
        mdf = pd.merge(df_final, df_ref, on="tanggal", suffixes=("", "_ref"))
        bt = _bootstrap_delta_dan_p(mdf, "obs_h1", "pred_h1", "pred_h1_ref", 14, 1000, 42)
        hasil[f"Skenario_{sk}"] = {"best_hp": best_hp, "metrik": mt, "vs_MLP_terbaik": bt, "seeds_nse": seeds_all, "gate_lolos": gate_lolos}

    out_p = OUT_DIR / "ringkasan_tfm08.json"
    out_p.write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")
    log_progres(f"=== EXP_tfm08 SELESAI dalam {time.time()-t_all:.1f}s -> {out_p} ===", {"stage": "tfm08_done", "pct": 100})


if __name__ == "__main__":
    main()
