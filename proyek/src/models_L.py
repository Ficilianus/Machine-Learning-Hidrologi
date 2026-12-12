"""
Arsitektur sekuensial dan ensemble lanjutan untuk seri eksperimen literatur (L01–L40).

Mencakup:
- Sekuens penuh (batch, seq_len, n_fitur): LSTM, GRU, CNN1D-LSTM, CNN1D-GRU,
  Attention-LSTM, Attention-GRU (Zhang 2024 STA), dan TCN.
- Super Learner (Tyralis 2021): Ridge, Lasso, RF, ExtraTrees, XGBoost, LightGBM, SVR RBF, MLP.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from torch.utils.data import DataLoader, TensorDataset

from src.models import _buat_loss_torch, atur_seed


class _SeqRNN(nn.Module):
    def __init__(self, kind: str, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        cls = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = cls(in_dim, hidden_dim, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(self.drop(out[:, -1, :]))


class _CNN1DRNN(nn.Module):
    """CNN1D-LSTM / CNN1D-GRU (Hasan 2025)."""

    def __init__(self, kind: str, in_dim: int, conv_ch: int, kernel_size: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, conv_ch, kernel_size=kernel_size, padding=pad),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        cls = nn.LSTM if kind == "cnn_lstm" else nn.GRU
        self.rnn = cls(conv_ch, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> conv1d (B, F, T) -> (B, T, C)
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.rnn(h)
        return self.head(out[:, -1, :])


class _AttentionRNN(nn.Module):
    """Spatial/Temporal Attention sederhana di atas LSTM/GRU (Zhang 2024 STA versi kecil)."""

    def __init__(self, kind: str, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        cls = nn.LSTM if kind == "attn_lstm" else nn.GRU
        self.rnn = cls(in_dim, hidden_dim, num_layers=1, batch_first=True)
        self.attn = nn.Linear(hidden_dim, 1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)  # (B, T, H)
        w = torch.softmax(self.attn(out), dim=1)  # (B, T, 1)
        ctx = torch.sum(w * out, dim=1)  # (B, H)
        return self.head(self.drop(ctx))


class _SeqTCN(nn.Module):
    """TCN 1D kausal terdilatasi untuk input sekuens (B, T, F)."""

    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        blocks: List[nn.Module] = []
        cur = in_dim
        for i in range(num_layers):
            dil = 2 ** i
            blocks.append(nn.Conv1d(cur, hidden_dim, kernel_size=2, padding=dil, dilation=dil))
            blocks.append(nn.ReLU())
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
            cur = hidden_dim
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x.transpose(1, 2))
        return self.head(h[:, :, -1])


class PembungkusSekuensL:
    """Pembungkus pelatihan & prediksi model sekuens 3D (N, seq_len, n_fitur)."""

    def __init__(self, arsitektur: str, params: Dict[str, Any], loss_name: str = "mse", seed: int = 42) -> None:
        self.arsitektur = arsitektur
        self.params = params
        self.loss_name = loss_name
        self.seed = seed
        self.scaler = StandardScaler()
        self.model: Optional[nn.Module] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _scale_3d(self, X3d: np.ndarray, fit: bool = False) -> np.ndarray:
        N, T, F = X3d.shape
        flat = X3d.reshape(-1, F)
        flat_s = self.scaler.fit_transform(flat) if fit else self.scaler.transform(flat)
        return flat_s.reshape(N, T, F)

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray) -> "PembungkusSekuensL":
        atur_seed(self.seed)
        X_tr_s = self._scale_3d(X_tr, fit=True)
        X_va_s = self._scale_3d(X_va, fit=False)
        in_dim = X_tr_s.shape[2]
        out_dim = y_tr.shape[1]
        hd = int(self.params.get("hidden_dim", 32))
        drop = float(self.params.get("dropout", 0.2))
        lr = float(self.params.get("lr", 0.001))
        bs = int(self.params.get("batch_size", 32))
        patience = int(self.params.get("patience", 30))

        if self.arsitektur in {"lstm", "gru"}:
            self.model = _SeqRNN(self.arsitektur, in_dim, hd, out_dim, drop).to(self.device)
        elif self.arsitektur in {"cnn_lstm", "cnn_gru"}:
            self.model = _CNN1DRNN(
                self.arsitektur, in_dim, int(self.params.get("conv_channels", 32)),
                int(self.params.get("kernel_size", 3)), hd, out_dim, drop
            ).to(self.device)
        elif self.arsitektur in {"attn_lstm", "attn_gru"}:
            self.model = _AttentionRNN(self.arsitektur, in_dim, hd, out_dim, drop).to(self.device)
        elif self.arsitektur == "tcn":
            self.model = _SeqTCN(in_dim, hd, int(self.params.get("num_layers", 3)), out_dim, drop).to(self.device)
        else:
            raise ValueError(f"Arsitektur sekuens tidak dikenal: {self.arsitektur}")

        loader = DataLoader(
            TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)),
            batch_size=bs,
            shuffle=False,
        )
        X_va_t = torch.tensor(X_va_s, dtype=torch.float32).to(self.device)
        y_va_t = torch.tensor(y_va, dtype=torch.float32).to(self.device)
        crit = _buat_loss_torch(self.loss_name, reduction="mean")
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)

        best_val, best_state, wait = float("inf"), None, 0
        for _ in range(100):
            self.model.train()
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                loss = crit(self.model(xb), yb)
                loss.backward()
                opt.step()
            self.model.eval()
            with torch.no_grad():
                v_loss = float(crit(self.model(X_va_t), y_va_t).item())
            if v_loss < best_val - 1e-6:
                best_val = v_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None
        self.model.eval()
        X_s = self._scale_3d(X, fit=False)
        with torch.no_grad():
            return self.model(torch.tensor(X_s, dtype=torch.float32).to(self.device)).cpu().numpy()


def buat_base_learner_super(nama: str, seed: int = 42) -> Tuple[Any, bool]:
    """Mengembalikan (estimator, perlu_scaling) untuk Super Learner L28 (Tyralis 2021)."""
    if nama == "ridge":
        return Ridge(alpha=10.0, random_state=seed), True
    if nama == "lasso":
        return MultiOutputRegressor(Lasso(alpha=0.01, max_iter=5000, random_state=seed)), True
    if nama == "rf":
        return RandomForestRegressor(n_estimators=200, max_depth=10, random_state=seed, n_jobs=-1), False
    if nama == "extratrees":
        return ExtraTreesRegressor(n_estimators=200, max_depth=10, random_state=seed, n_jobs=-1), False
    if nama == "xgboost":
        from xgboost import XGBRegressor
        return MultiOutputRegressor(XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.05, random_state=seed, n_jobs=-1, verbosity=0)), False
    if nama == "lightgbm":
        from lightgbm import LGBMRegressor
        return MultiOutputRegressor(LGBMRegressor(n_estimators=250, num_leaves=15, learning_rate=0.05, random_state=seed, n_jobs=-1, verbose=-1)), False
    if nama == "svr_rbf":
        return MultiOutputRegressor(SVR(kernel="rbf", C=5.0, epsilon=0.1)), True
    if nama == "mlp":
        return MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=400, early_stopping=True, random_state=seed), True
    raise ValueError(f"Base learner tidak dikenal: {nama}")
