"""
Modul definisi dan pelatihan model hidrologi & machine learning.

Mendukung:
- Pembanding: persistence, klimatologi, ridge (AR/ARX)
- Pohon keputusan: random_forest, xgboost, lightgbm (termasuk loss Huber & Kuantil)
- Jaringan saraf (PyTorch): mlp, gru, lstm, tcn dengan early stopping & multi-seed
- Pencarian hiperparameter opsional (Random Search / Optuna)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import f1_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def atur_seed(seed: int) -> None:
    """Menetapkan random seed untuk NumPy dan PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelPersistence:
    """Model pembanding persistence: memprediksi Q(t+h) = Q(t) untuk semua horizon."""

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> "ModelPersistence":
        return self

    def predict(self, X: np.ndarray, debit_sekarang: np.ndarray, n_horizon: int = 3) -> np.ndarray:
        return np.repeat(debit_sekarang.reshape(-1, 1), n_horizon, axis=1)


class ModelKlimatologi:
    """Model pembanding klimatologi: rata-rata debit per bulan dari data latih."""

    def __init__(self) -> None:
        self.rata_bulanan: Dict[int, np.ndarray] = {}
        self.rata_global: np.ndarray = np.zeros(3)

    def fit(self, tanggal: pd.Series, y: np.ndarray) -> "ModelKlimatologi":
        bulan = pd.to_datetime(tanggal).dt.month.to_numpy()
        self.rata_global = np.nanmean(y, axis=0)
        for b in range(1, 13):
            mask = bulan == b
            self.rata_bulanan[b] = np.nanmean(y[mask], axis=0) if mask.any() else self.rata_global
        return self

    def predict(self, tanggal: pd.Series) -> np.ndarray:
        bulan = pd.to_datetime(tanggal).dt.month.to_numpy()
        return np.vstack([self.rata_bulanan[int(b)] for b in bulan])


# ==============================================================================
# ARSITEKTUR PYTORCH (MLP, GRU, LSTM, TCN)
# ==============================================================================
class _MLPNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        cur = in_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(cur, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            cur = hidden_dim
        layers.append(nn.Linear(cur, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _RNNNet(nn.Module):
    def __init__(self, kind: str, in_dim: int, hidden_dim: int, num_layers: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        drop_rnn = dropout if num_layers > 1 else 0.0
        cls = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = cls(in_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=drop_rnn)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x berbentuk (batch, seq_len=1 atau T, fitur)
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])


class _TCNNet(nn.Module):
    """Temporal Convolutional Network sederhana dengan konvolusi kausal terdilatasi 1D."""

    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        blocks: List[nn.Module] = []
        cur = in_dim
        for i in range(num_layers):
            dilation = 2 ** i
            pad = dilation  # kernel_size=2 -> causal padding sederhana
            blocks.append(nn.Conv1d(cur, hidden_dim, kernel_size=2, padding=pad, dilation=dilation))
            blocks.append(nn.ReLU())
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
            cur = hidden_dim
        self.conv = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, feat) -> (batch, feat, seq_len)
        xt = x.transpose(1, 2)
        h = self.conv(xt)
        return self.head(h[:, :, -1])


def _buat_loss_torch(nama_loss: str, reduction: str = "mean") -> nn.Module:
    if nama_loss == "huber":
        return nn.HuberLoss(delta=1.0, reduction=reduction)
    if nama_loss.startswith("quantile_"):
        q = float(nama_loss.split("_")[1])
        class PinballLoss(nn.Module):
            def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                err = target - pred
                loss = torch.maximum(q * err, (q - 1.0) * err)
                return loss if reduction == "none" else torch.mean(loss)
        return PinballLoss()
    return nn.MSELoss(reduction=reduction)


class PembungkusNeural:
    """Pembungkus pelatihan & prediksi model neural PyTorch dengan early stopping & bobot sampel."""

    def __init__(
        self,
        jenis: str,
        params: Dict[str, Any],
        loss_name: str,
        cfg_neural: Dict[str, Any],
        seed: int,
        standardize_target: bool = False,
    ) -> None:
        self.jenis = jenis
        self.params = params
        self.loss_name = loss_name
        self.cfg_neural = cfg_neural
        self.seed = seed
        self.standardize_target = standardize_target
        self.scaler = StandardScaler()
        self.y_scaler = StandardScaler() if standardize_target else None
        self.model: Optional[nn.Module] = None
        dev = cfg_neural.get("device", "auto")
        self.device = torch.device("cuda" if (dev == "auto" and torch.cuda.is_available()) or dev == "cuda" else "cpu")

    def _bentuk_input(self, X_scaled: np.ndarray) -> torch.Tensor:
        # Untuk RNN/TCN kita beri dimensi sekuens = 1 karena fitur lag sudah disusun sebagai kolom tabular
        t = torch.tensor(X_scaled, dtype=torch.float32)
        if self.jenis in {"gru", "lstm", "tcn"}:
            return t.unsqueeze(1)
        return t

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "PembungkusNeural":
        atur_seed(self.seed)
        X_tr_s = self.scaler.fit_transform(X_train)
        X_va_s = self.scaler.transform(X_val)

        if self.y_scaler is not None:
            y_tr_in = self.y_scaler.fit_transform(y_train)
            y_va_in = self.y_scaler.transform(y_val)
        else:
            y_tr_in, y_va_in = y_train, y_val

        in_dim = X_tr_s.shape[1]
        out_dim = y_tr_in.shape[1]
        h_dim = int(self.params.get("hidden_dim", 64))
        n_lay = int(self.params.get("num_layers", 2))
        drop = float(self.params.get("dropout", 0.1))
        lr = float(self.params.get("lr", self.cfg_neural.get("learning_rate_default", 0.001)))
        wd = float(self.params.get("weight_decay", 0.0))
        bs = int(self.params.get("batch_size", self.cfg_neural.get("batch_size_default", 32)))
        max_ep = int(self.params.get("max_epochs", self.cfg_neural.get("max_epochs", 120)))
        patience = int(self.params.get("patience", self.cfg_neural.get("early_stopping_patience", 10)))

        if self.jenis == "mlp":
            self.model = _MLPNet(in_dim, h_dim, n_lay, out_dim, drop).to(self.device)
        elif self.jenis in {"gru", "lstm"}:
            self.model = _RNNNet(self.jenis, in_dim, h_dim, n_lay, out_dim, drop).to(self.device)
        elif self.jenis == "tcn":
            self.model = _TCNNet(in_dim, h_dim, n_lay, out_dim, drop).to(self.device)
        else:
            raise ValueError(f"Jenis neural tidak dikenal: {self.jenis}")

        w_tr = np.ones(len(y_tr_in), dtype=np.float32) if sample_weight is None else sample_weight.astype(np.float32)
        loader = DataLoader(
            TensorDataset(
                self._bentuk_input(X_tr_s),
                torch.tensor(y_tr_in, dtype=torch.float32),
                torch.tensor(w_tr, dtype=torch.float32),
            ),
            batch_size=bs,
            shuffle=False,  # Jaga urutan kronologis
        )
        X_va_t = self._bentuk_input(X_va_s).to(self.device)
        y_va_t = torch.tensor(y_va_in, dtype=torch.float32).to(self.device)

        crit_none = _buat_loss_torch(self.loss_name, reduction="none")
        crit_mean = _buat_loss_torch(self.loss_name, reduction="mean")
        opt = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)

        best_val = float("inf")
        best_state = None
        wait = 0

        for _ in range(max_ep):
            self.model.train()
            for xb, yb, wb in loader:
                xb, yb, wb = xb.to(self.device), yb.to(self.device), wb.to(self.device)
                opt.zero_grad()
                raw_loss = crit_none(self.model(xb), yb)
                loss = torch.mean(raw_loss * wb.unsqueeze(1))
                loss.backward()
                opt.step()

            self.model.eval()
            with torch.no_grad():
                val_loss = float(crit_mean(self.model(X_va_t), y_va_t).item())

            if val_loss < best_val - 1e-6:
                best_val = val_loss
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
        X_s = self.scaler.transform(X)
        with torch.no_grad():
            pred = self.model(self._bentuk_input(X_s).to(self.device)).cpu().numpy()
        if self.y_scaler is not None:
            pred = self.y_scaler.inverse_transform(pred)
        return pred


def buat_model_tabular(
    nama_model: str,
    params: Dict[str, Any],
    loss_name: str,
    seed: int,
) -> Any:
    """Membuat instance model sklearn / XGBoost / LightGBM untuk multi-horizon."""
    if nama_model == "ridge":
        alpha = float(params.get("alpha", 1.0))
        return Ridge(alpha=alpha, random_state=seed)

    if nama_model == "elasticnet":
        return MultiOutputRegressor(
            ElasticNet(
                alpha=float(params.get("alpha", 1.0)),
                l1_ratio=float(params.get("l1_ratio", 0.5)),
                max_iter=5000,
                random_state=seed,
            )
        )

    if nama_model == "random_forest":
        return RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=params.get("max_depth", 12),
            random_state=seed,
            n_jobs=-1,
        )

    if nama_model == "xgboost":
        from xgboost import XGBRegressor
        obj = "reg:pseudohubererror" if loss_name == "huber" else "reg:squarederror"
        xgb_kwargs: Dict[str, Any] = {
            "n_estimators": int(params.get("n_estimators", 300)),
            "max_depth": int(params.get("max_depth", 5)),
            "learning_rate": float(params.get("learning_rate", 0.05)),
            "objective": obj,
            "random_state": seed,
            "n_jobs": -1,
            "verbosity": 0,
        }
        for opt_k in ("min_child_weight", "subsample", "colsample_bytree", "reg_lambda"):
            if opt_k in params:
                xgb_kwargs[opt_k] = float(params[opt_k])
        return MultiOutputRegressor(XGBRegressor(**xgb_kwargs))

    if nama_model == "lightgbm":
        from lightgbm import LGBMRegressor
        kwargs: Dict[str, Any] = {
            "n_estimators": int(params.get("n_estimators", 300)),
            "num_leaves": int(params.get("num_leaves", 31)),
            "learning_rate": float(params.get("learning_rate", 0.05)),
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        if "min_data_in_leaf" in params:
            kwargs["min_child_samples"] = int(params["min_data_in_leaf"])
        if loss_name == "huber":
            kwargs["objective"] = "huber"
            if "huber_alpha" in params:
                kwargs["alpha"] = float(params["huber_alpha"])
        elif loss_name.startswith("quantile_"):
            kwargs["objective"] = "quantile"
            kwargs["alpha"] = float(loss_name.split("_")[1])
        else:
            kwargs["objective"] = "regression"
        return MultiOutputRegressor(LGBMRegressor(**kwargs))

    raise ValueError(f"Model tabular tidak dikenal: {nama_model}")


def kalibrasi_bias_isotonik(
    y_val_obs: np.ndarray,
    y_val_pred: np.ndarray,
    y_test_pred: np.ndarray,
) -> np.ndarray:
    """Koreksi bias pasca-model menggunakan regresi isotonik per horizon pada data validasi."""
    out = np.zeros_like(y_test_pred)
    for j in range(y_val_obs.shape[1]):
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(y_val_pred[:, j], y_val_obs[:, j])
        out[:, j] = iso.predict(y_test_pred[:, j])
    return out


def latih_klasifikator_naik(
    jenis: str,
    X_tr: np.ndarray,
    y_tr_bin: np.ndarray,
    X_va: np.ndarray,
    y_va_bin: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """
    Melatih klasifikator langsung untuk status 'naik' dengan class weight seimbang
    dan mengoptimalkan ambang probabilitas terhadap F1 pada himpunan validasi.
    """
    sc = StandardScaler()
    X_tr_in = sc.fit_transform(X_tr) if jenis == "logreg" else X_tr
    X_va_in = sc.transform(X_va) if jenis == "logreg" else X_va
    X_te_in = sc.transform(X_te) if jenis == "logreg" else X_te

    if jenis == "logreg":
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
    elif jenis == "xgb_cls":
        from xgboost import XGBClassifier
        pos = max(int(np.sum(y_tr_bin == 1)), 1)
        neg = max(int(np.sum(y_tr_bin == 0)), 1)
        clf = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            scale_pos_weight=neg / pos, random_state=seed, n_jobs=-1, verbosity=0,
        )
    else:
        raise ValueError(f"Klasifikator tidak dikenal: {jenis}")

    clf.fit(X_tr_in, y_tr_bin)
    prob_va = clf.predict_proba(X_va_in)[:, 1]
    prob_te = clf.predict_proba(X_te_in)[:, 1]

    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.20, 0.80, 25):
        f1 = f1_score(y_va_bin, (prob_va >= thr).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)

    return (prob_te >= best_thr).astype(int), best_thr
