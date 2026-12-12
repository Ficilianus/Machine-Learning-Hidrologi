"""
Definisi 22 Model Asli Blok 2 (9 Tabular + 13 Arsitektur Neural PyTorch GPU)
===========================================================================
Tidak ada fallback diam-diam dan tidak ada alias: setiap model dari 22 keluarga
adalah implementasi asli dengan grid hiperparameter untuk nested inner CV.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TABULAR_MODELS = [
    "Ridge", "ElasticNet", "SVR-RBF", "KNN",
    "RandomForest", "ExtraTrees", "XGBoost", "LightGBM", "CatBoost",
]
NEURAL_TABULAR_MODELS = ["MLP", "TiDE"]
NEURAL_SEQ_MODELS = [
    "LSTM", "GRU", "BiLSTM", "CNN1D-LSTM", "TCN",
    "Attention-LSTM", "Transformer", "TFT", "N-HiTS", "TSMixer", "PatchTST",
]
ALL_22_MODELS = TABULAR_MODELS + ["MLP", "LSTM", "GRU", "BiLSTM", "CNN1D-LSTM", "TCN", "Attention-LSTM", "Transformer", "TFT", "N-HiTS", "TiDE", "TSMixer", "PatchTST"]
FS3_ELIGIBLE_MODELS = ["Ridge", "ElasticNet", "XGBoost", "LightGBM", "CatBoost"]


def get_hp_grid(model_name: str) -> List[Dict[str, Any]]:
    """Grid hiperparameter ringkas namun bermakna untuk nested inner validation."""
    grids: Dict[str, List[Dict[str, Any]]] = {
        "Ridge": [{"alpha": 1.0}, {"alpha": 10.0}, {"alpha": 50.0}, {"alpha": 200.0}],
        "ElasticNet": [
            {"alpha": 0.005, "l1_ratio": 0.2},
            {"alpha": 0.02, "l1_ratio": 0.5},
            {"alpha": 0.1, "l1_ratio": 0.2},
        ],
        "SVR-RBF": [
            {"C": 1.0, "epsilon": 0.05},
            {"C": 5.0, "epsilon": 0.02},
            {"C": 15.0, "epsilon": 0.05},
        ],
        "KNN": [
            {"n_neighbors": 7, "weights": "distance"},
            {"n_neighbors": 15, "weights": "distance"},
            {"n_neighbors": 31, "weights": "distance"},
        ],
        "RandomForest": [
            {"n_estimators": 150, "max_depth": 10, "min_samples_leaf": 3},
            {"n_estimators": 200, "max_depth": 16, "min_samples_leaf": 2},
            {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 5},
        ],
        "ExtraTrees": [
            {"n_estimators": 150, "max_depth": 12, "min_samples_leaf": 2},
            {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 2},
            {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 4},
        ],
        "XGBoost": [
            {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.04, "subsample": 0.8},
            {"n_estimators": 250, "max_depth": 5, "learning_rate": 0.03, "subsample": 0.8},
            {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.06, "subsample": 0.85},
        ],
        "LightGBM": [
            {"n_estimators": 200, "num_leaves": 15, "learning_rate": 0.04, "min_child_samples": 20},
            {"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 25},
            {"n_estimators": 150, "num_leaves": 12, "learning_rate": 0.06, "min_child_samples": 15},
        ],
        "CatBoost": [
            {"iterations": 300, "depth": 4, "learning_rate": 0.04},
            {"iterations": 400, "depth": 6, "learning_rate": 0.03},
            {"iterations": 250, "depth": 5, "learning_rate": 0.06},
        ],
    }
    if model_name in grids:
        return grids[model_name]
    # Grid untuk 13 model neural (hidden/lr/dropout)
    return [
        {"hidden": 32, "lr": 1.5e-3, "dropout": 0.15},
        {"hidden": 64, "lr": 1.0e-3, "dropout": 0.20},
        {"hidden": 48, "lr": 7e-4, "dropout": 0.10},
    ]


def buat_model_tabular(model_name: str, hp: Dict[str, Any], seed: int = 42):
    if model_name == "Ridge":
        return Ridge(alpha=hp["alpha"], random_state=seed)
    if model_name == "ElasticNet":
        return MultiOutputRegressor(ElasticNet(alpha=hp["alpha"], l1_ratio=hp["l1_ratio"], max_iter=3000, random_state=seed))
    if model_name == "SVR-RBF":
        return MultiOutputRegressor(SVR(kernel="rbf", C=hp["C"], epsilon=hp["epsilon"]))
    if model_name == "KNN":
        return KNeighborsRegressor(n_neighbors=hp["n_neighbors"], weights=hp["weights"], n_jobs=-1)
    if model_name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=hp["n_estimators"], max_depth=hp["max_depth"],
            min_samples_leaf=hp["min_samples_leaf"], random_state=seed, n_jobs=-1,
        )
    if model_name == "ExtraTrees":
        return ExtraTreesRegressor(
            n_estimators=hp["n_estimators"], max_depth=hp["max_depth"],
            min_samples_leaf=hp["min_samples_leaf"], random_state=seed, n_jobs=-1,
        )
    if model_name == "XGBoost":
        return MultiOutputRegressor(XGBRegressor(
            n_estimators=hp["n_estimators"], max_depth=hp["max_depth"],
            learning_rate=hp["learning_rate"], subsample=hp["subsample"],
            colsample_bytree=0.85, random_state=seed, n_jobs=-1, verbosity=0,
        ))
    if model_name == "LightGBM":
        return MultiOutputRegressor(LGBMRegressor(
            n_estimators=hp["n_estimators"], num_leaves=hp["num_leaves"],
            learning_rate=hp["learning_rate"], min_child_samples=hp["min_child_samples"],
            subsample=0.8, random_state=seed, n_jobs=-1, verbose=-1,
        ))
    if model_name == "CatBoost":
        return MultiOutputRegressor(CatBoostRegressor(
            iterations=hp["iterations"], depth=hp["depth"],
            learning_rate=hp["learning_rate"], random_seed=seed,
            thread_count=-1, verbose=0, allow_writing_files=False,
        ))
    raise ValueError(f"Model tabular tidak dikenal: {model_name}")


# ==============================================================================
# 13 ARSITEKTUR NEURAL PYTORCH ASLI
# ==============================================================================
class _MLPNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float, out_dim: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden * 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class _TiDENet(nn.Module):
    """Time-series Dense Encoder (Das et al. 2023): Residual MLP encoder + linear skip."""
    def __init__(self, in_dim: int, hidden: int, dropout: float, out_dim: int = 3):
        super().__init__()
        self.skip = nn.Linear(in_dim, out_dim)
        self.enc1 = nn.Linear(in_dim, hidden)
        self.enc2 = nn.Linear(hidden, hidden)
        self.dec = nn.Linear(hidden, out_dim)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.drop(torch.relu(self.enc1(x)))
        h = self.norm(h + self.drop(torch.relu(self.enc2(h))))
        return self.skip(x) + self.dec(h)


class _RNNNet(nn.Module):
    def __init__(self, kind: str, in_dim: int, hidden: int, dropout: float, out_dim: int = 3):
        super().__init__()
        bi = (kind == "BiLSTM")
        rnn_cls = nn.GRU if kind == "GRU" else nn.LSTM
        self.rnn = rnn_cls(in_dim, hidden, num_layers=2, batch_first=True, dropout=dropout, bidirectional=bi)
        self.head = nn.Linear(hidden * (2 if bi else 1), out_dim)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])


class _CNN1DLSTMNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float, out_dim: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x):
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(z)
        return self.head(out[:, -1, :])


class _TCNBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, dilation: int, dropout: float):
        super().__init__()
        pad = (3 - 1) * dilation
        self.pad = pad
        self.conv1 = nn.Conv1d(in_c, out_c, kernel_size=3, dilation=dilation, padding=pad)
        self.conv2 = nn.Conv1d(out_c, out_c, kernel_size=3, dilation=dilation, padding=pad)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        h = torch.relu(self.conv1(x)[:, :, :-self.pad])
        h = self.drop(h)
        h = torch.relu(self.conv2(h)[:, :, :-self.pad])
        h = self.drop(h)
        return torch.relu(h + self.res(x))


class _TCNNet(nn.Module):
    """Temporal Convolutional Network kausal (dilated 1, 2, 4)."""
    def __init__(self, in_dim: int, hidden: int, dropout: float, out_dim: int = 3):
        super().__init__()
        self.b1 = _TCNBlock(in_dim, hidden, dilation=1, dropout=dropout)
        self.b2 = _TCNBlock(hidden, hidden, dilation=2, dropout=dropout)
        self.b3 = _TCNBlock(hidden, hidden, dilation=4, dropout=dropout)
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x):
        z = x.transpose(1, 2)
        z = self.b3(self.b2(self.b1(z)))
        return self.head(z[:, :, -1])


class _AttentionLSTMNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float, out_dim: int = 3):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.attn = nn.Linear(hidden, 1)
        self.head = nn.Linear(hidden * 2, out_dim)

    def forward(self, x):
        out, _ = self.lstm(x)  # (B, W, H)
        w = torch.softmax(self.attn(out), dim=1)
        ctx = torch.sum(w * out, dim=1)
        return self.head(torch.cat([ctx, out[:, -1, :]], dim=-1))


class _TransformerNet(nn.Module):
    def __init__(self, in_dim: int, seq_len: int, hidden: int, dropout: float, out_dim: int = 3):
        super().__init__()
        d_model = max(32, (hidden // 4) * 4)
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, x):
        z = self.proj(x) + self.pos[:, :x.size(1), :]
        z = self.enc(z)
        return self.head(z[:, -1, :])


class _GRN(nn.Module):
    def __init__(self, d: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d * 2)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        h = torch.nn.functional.elu(self.fc1(x))
        h = self.drop(self.fc2(h))
        a, b = h.chunk(2, dim=-1)
        return self.norm(x + a * torch.sigmoid(b))


class _TFTNet(nn.Module):
    """Temporal Fusion Transformer ringkas: Variable Selection + LSTM + Multihead Attn + GRN."""
    def __init__(self, in_dim: int, hidden: int, dropout: float, out_dim: int = 3):
        super().__init__()
        d = max(32, (hidden // 4) * 4)
        self.vsn = nn.Sequential(nn.Linear(in_dim, in_dim), nn.Softmax(dim=-1))
        self.in_proj = nn.Linear(in_dim, d)
        self.lstm = nn.LSTM(d, d, num_layers=1, batch_first=True)
        self.attn = nn.MultiheadAttention(d, num_heads=4, dropout=dropout, batch_first=True)
        self.grn = _GRN(d, dropout)
        self.head = nn.Linear(d, out_dim)

    def forward(self, x):
        w = self.vsn(x)
        h = self.in_proj(x * w)
        h, _ = self.lstm(h)
        a, _ = self.attn(h, h, h)
        z = self.grn(h + a)
        return self.head(z[:, -1, :])


class _NHiTSNet(nn.Module):
    """N-HiTS multi-rate pooling stacks (Challu et al. 2023)."""
    def __init__(self, in_dim: int, seq_len: int, hidden: int, dropout: float, out_dim: int = 3):
        super().__init__()
        self.pools = nn.ModuleList([nn.AvgPool1d(k, stride=k, ceil_mode=True) for k in (1, 2, 4)])
        self.stacks = nn.ModuleList()
        for k in (1, 2, 4):
            l_k = int(np.ceil(seq_len / k))
            self.stacks.append(nn.Sequential(
                nn.Linear(in_dim * l_k, hidden), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden, out_dim),
            ))

    def forward(self, x):
        xt = x.transpose(1, 2)  # (B, C, W)
        out = 0.0
        for pool, stack in zip(self.pools, self.stacks):
            p = pool(xt).flatten(1)
            out = out + stack(p)
        return out


class _TSMixerNet(nn.Module):
    """TSMixer (Chen et al. 2023): alternating time-mixing & feature-mixing MLPs."""
    def __init__(self, in_dim: int, seq_len: int, hidden: int, dropout: float, out_dim: int = 3):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.norm_t1 = nn.LayerNorm(hidden)
        self.time_mlp1 = nn.Sequential(nn.Linear(seq_len, seq_len), nn.ReLU(), nn.Dropout(dropout), nn.Linear(seq_len, seq_len))
        self.norm_f1 = nn.LayerNorm(hidden)
        self.feat_mlp1 = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.norm_t2 = nn.LayerNorm(hidden)
        self.time_mlp2 = nn.Sequential(nn.Linear(seq_len, seq_len), nn.ReLU(), nn.Dropout(dropout), nn.Linear(seq_len, seq_len))
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x):
        z = self.in_proj(x)
        z = z + self.time_mlp1(self.norm_t1(z).transpose(1, 2)).transpose(1, 2)
        z = z + self.feat_mlp1(self.norm_f1(z))
        z = z + self.time_mlp2(self.norm_t2(z).transpose(1, 2)).transpose(1, 2)
        return self.head(z.mean(dim=1))


class _PatchTSTNet(nn.Module):
    """PatchTST (Nie et al. 2023): temporal patching + Transformer encoder."""
    def __init__(self, in_dim: int, seq_len: int, hidden: int, dropout: float, out_dim: int = 3):
        super().__init__()
        self.patch_len = 4
        self.stride = 2
        n_patches = (seq_len - self.patch_len) // self.stride + 1
        d_model = max(32, (hidden // 4) * 4)
        self.patch_proj = nn.Linear(in_dim * self.patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(d_model * n_patches, out_dim)

    def forward(self, x):
        # x: (B, W, C) -> unfold along time
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B, n_p, C, patch_len)
        b, n_p, c, pl = patches.shape
        z = self.patch_proj(patches.reshape(b, n_p, c * pl)) + self.pos
        z = self.enc(z)
        return self.head(z.reshape(b, -1))


def buat_model_neural(model_name: str, in_dim: int, seq_len: int, hp: Dict[str, Any]) -> nn.Module:
    h, dr = int(hp["hidden"]), float(hp["dropout"])
    if model_name == "MLP":
        return _MLPNet(in_dim, h, dr)
    if model_name == "TiDE":
        return _TiDENet(in_dim, h, dr)
    if model_name in ("LSTM", "GRU", "BiLSTM"):
        return _RNNNet(model_name, in_dim, h, dr)
    if model_name == "CNN1D-LSTM":
        return _CNN1DLSTMNet(in_dim, h, dr)
    if model_name == "TCN":
        return _TCNNet(in_dim, h, dr)
    if model_name == "Attention-LSTM":
        return _AttentionLSTMNet(in_dim, h, dr)
    if model_name == "Transformer":
        return _TransformerNet(in_dim, seq_len, h, dr)
    if model_name == "TFT":
        return _TFTNet(in_dim, h, dr)
    if model_name == "N-HiTS":
        return _NHiTSNet(in_dim, seq_len, h, dr)
    if model_name == "TSMixer":
        return _TSMixerNet(in_dim, seq_len, h, dr)
    if model_name == "PatchTST":
        return _PatchTSTNet(in_dim, seq_len, h, dr)
    raise ValueError(f"Model neural tidak dikenal: {model_name}")


def latih_neural_gpu(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    lr: float = 1e-3,
    seed: int = 42,
    max_epochs: int = 55,
    patience: int = 10,
    batch_size: int = 128,
    history_csv: Path | None = None,
) -> Tuple[nn.Module, float]:
    """Pelatihan vektorisasi penuh di GPU (tanpa overhead DataLoader) + early stopping + simpan kurva latih."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.MSELoss()

    Xtr_t = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    ytr_t = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
    Xva_t = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)
    yva_t = torch.tensor(y_va, dtype=torch.float32, device=DEVICE)
    n_tr = Xtr_t.size(0)

    best_val = float("inf")
    best_state = None
    no_imp = 0
    hist_rows = []

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        tr_loss_sum = 0.0
        n_b = 0
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            n_b += 1

        model.eval()
        with torch.no_grad():
            va_loss = float(crit(model(Xva_t), yva_t).item())
        tr_loss = tr_loss_sum / max(n_b, 1)
        hist_rows.append({"epoch": ep, "train_loss": round(tr_loss, 6), "val_loss": round(va_loss, 6)})

        if va_loss < best_val - 1e-6:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if history_csv is not None:
        history_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(hist_rows).to_csv(history_csv, index=False)
    return model, best_val
