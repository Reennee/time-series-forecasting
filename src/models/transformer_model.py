"""
Model 3 – Temporal Transformer (Encoder-Only)
=============================================
Neural network approach using PyTorch.

Architecture
------------
  Input (seq_len, 1)
    → Linear projection to d_model
    → Positional Encoding (sinusoidal)
    → TransformerEncoder (nhead=4, num_layers=2, dim_feedforward=4×d_model)
    → Mean-pool over time dimension
    → Linear(d_model → 1)

The model learns self-attention weights across the entire lookback window,
allowing it to focus on the most relevant past time steps regardless of
their position in the sequence.  This is especially useful for network
traffic, which has both short-range (hour-of-day) and long-range
(day-of-week) periodicity.

Why Transformer for this data
------------------------------
The self-attention mechanism can model dependencies at arbitrary time lags
without the vanishing-gradient problem that affects deep RNNs.  For
periodic signals with multiple seasonalities (daily and weekly), the
attention weights can align to the same phase in previous periods,
effectively learning to "look back" 144 or 1008 steps simultaneously.

Preprocessing
-------------
Same as LSTM: per-area Min-Max normalisation to [0, 1], sliding window
of length LOOKBACK.  Same train/val split (80/20 time-ordered).
"""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    LOOKBACK,
    RANDOM_SEED,
    TEST_END,
    TEST_START,
    TF_BATCH,
    TF_D_MODEL,
    TF_DROPOUT,
    TF_EPOCHS,
    TF_LAYERS,
    TF_LR,
    TF_NHEAD,
    TF_PATIENCE,
)

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Positional Encoding ───────────────────────────────────────────────────────

class _PositionalEncoding(nn.Module):
    """
    Standard sinusoidal positional encoding (Vaswani et al., 2017).

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


# ── PyTorch Module ────────────────────────────────────────────────────────────

class _TransformerNet(nn.Module):
    """
    Encoder-only Transformer for univariate time-series regression.

    Input shape  : (batch, seq_len, 1)
    Output shape : (batch,)
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dropout: float,
        seq_len: int,
    ):
        super().__init__()
        self.input_proj  = nn.Linear(1, d_model)
        self.pos_enc     = _PositionalEncoding(d_model, max_len=seq_len + 1, dropout=dropout)
        encoder_layer    = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=True,      # Pre-norm (more stable training)
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc      = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, 1)
        z = self.input_proj(x)          # (batch, seq_len, d_model)
        z = self.pos_enc(z)
        z = self.encoder(z)             # (batch, seq_len, d_model)
        z = z.mean(dim=1)               # global average pooling over time
        return self.fc(z).squeeze(1)    # (batch,)


# ── Dataset helpers (shared with LSTM but reproduced for modularity) ──────────

def _make_sequences(values: np.ndarray, lookback: int):
    X, y = [], []
    for i in range(len(values) - lookback):
        X.append(values[i : i + lookback])
        y.append(values[i + lookback])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ── Main Transformer class ────────────────────────────────────────────────────

class TransformerModel:
    """
    Sklearn-style wrapper around _TransformerNet.

    Parameters
    ----------
    lookback  : input sequence length (default 1 week = 1008 steps)
    d_model   : embedding dimension
    nhead     : number of attention heads (d_model must be divisible by nhead)
    num_layers: number of TransformerEncoder layers
    dropout   : attention and feedforward dropout
    lr        : Adam learning rate
    epochs    : maximum training epochs
    batch     : mini-batch size
    patience  : early-stopping patience
    """

    def __init__(
        self,
        lookback: int   = LOOKBACK,
        d_model: int    = TF_D_MODEL,
        nhead: int      = TF_NHEAD,
        num_layers: int = TF_LAYERS,
        dropout: float  = TF_DROPOUT,
        lr: float       = TF_LR,
        epochs: int     = TF_EPOCHS,
        batch: int      = TF_BATCH,
        patience: int   = TF_PATIENCE,
    ):
        self.lookback   = lookback
        self.d_model    = d_model
        self.nhead      = nhead
        self.num_layers = num_layers
        self.dropout    = dropout
        self.lr         = lr
        self.epochs     = epochs
        self.batch      = batch
        self.patience   = patience

        self._net: Optional[_TransformerNet] = None
        self._scaler = MinMaxScaler(feature_range=(0, 1))
        self.train_time: float = 0.0
        self.inference_time: float = 0.0
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []

    # ── Fit ──────────────────────────────────────────────────────────────────

    def fit(self, train: pd.Series, verbose: bool = True) -> "TransformerModel":
        """
        Fit the Transformer on the training series.

        Parameters
        ----------
        train   : pd.Series, complete training time series (no NaN)
        verbose : print epoch losses
        """
        raw    = train.values.reshape(-1, 1).astype(np.float32)
        scaled = self._scaler.fit_transform(raw).flatten()

        X, y = _make_sequences(scaled, self.lookback)
        split = int(len(X) * 0.8)
        X_tr, X_val = X[:split], X[split:]
        y_tr, y_val = y[:split], y[split:]

        def _loader(X_, y_, shuffle):
            ds = TensorDataset(
                torch.from_numpy(X_).unsqueeze(-1),
                torch.from_numpy(y_),
            )
            return DataLoader(ds, batch_size=self.batch, shuffle=shuffle)

        tr_loader  = _loader(X_tr, y_tr, shuffle=True)
        val_loader = _loader(X_val, y_val, shuffle=False)

        self._net = _TransformerNet(
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dropout=self.dropout,
            seq_len=self.lookback,
        ).to(DEVICE)

        optimiser = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiser, mode="min", factor=0.5, patience=3
        )
        criterion = nn.MSELoss()

        best_val   = float("inf")
        best_state = None
        no_improve = 0

        n_params = sum(p.numel() for p in self._net.parameters() if p.requires_grad)
        if verbose:
            print(
                f"  Training Transformer (d_model={self.d_model}, nhead={self.nhead}, "
                f"layers={self.num_layers}, params={n_params:,}) on {DEVICE} …"
            )

        t0 = time.perf_counter()

        for epoch in range(1, self.epochs + 1):
            # --- train ---
            self._net.train()
            tr_loss = 0.0
            for xb, yb in tr_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optimiser.zero_grad()
                pred = self._net(xb)
                loss = criterion(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self._net.parameters(), max_norm=1.0)
                optimiser.step()
                tr_loss += loss.item() * len(xb)
            tr_loss /= len(X_tr)

            # --- validate ---
            self._net.eval()
            val_loss = 0.0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    pred = self._net(xb)
                    val_loss += criterion(pred, yb).item() * len(xb)
            val_loss /= max(len(X_val), 1)

            scheduler.step(val_loss)
            self.train_losses.append(tr_loss)
            self.val_losses.append(val_loss)

            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in self._net.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            if verbose and epoch % 10 == 0:
                print(f"  Epoch {epoch:3d}/{self.epochs}  "
                      f"train={tr_loss:.6f}  val={val_loss:.6f}")

            if no_improve >= self.patience:
                if verbose:
                    print(f"  Early stopping at epoch {epoch}")
                break

        self.train_time = time.perf_counter() - t0
        if best_state is not None:
            self._net.load_state_dict(best_state)
        if verbose:
            print(f"  Training complete in {self.train_time:.1f}s")

        self._scaled_train = scaled
        return self

    # ── Rolling one-step-ahead forecast ──────────────────────────────────────

    def rolling_forecast(
        self,
        test: pd.Series,
        verbose: bool = True,
    ) -> pd.Series:
        """
        Rolling one-step-ahead forecast (same protocol as LSTMModel).
        """
        if self._net is None:
            raise RuntimeError("Call fit() before rolling_forecast().")

        self._net.eval()

        history = list(self._scaled_train[-self.lookback:])
        test_scaled = self._scaler.transform(
            test.values.reshape(-1, 1).astype(np.float32)
        ).flatten()

        predictions_scaled = []
        t0 = time.perf_counter()

        with torch.no_grad():
            for i, true_scaled in enumerate(test_scaled):
                window = np.array(history[-self.lookback:], dtype=np.float32)
                x = torch.from_numpy(window).unsqueeze(0).unsqueeze(-1).to(DEVICE)
                pred_scaled = self._net(x).item()
                predictions_scaled.append(pred_scaled)
                history.append(float(true_scaled))

                if verbose and (i + 1) % 100 == 0:
                    print(f"  Rolling forecast: {i+1}/{len(test)} steps …")

        self.inference_time = time.perf_counter() - t0

        pred_arr = np.array(predictions_scaled, dtype=np.float32).reshape(-1, 1)
        predictions = self._scaler.inverse_transform(pred_arr).flatten()
        predictions = np.clip(predictions, 0, None)

        return pd.Series(predictions, index=test.index, name="Transformer_forecast")

    def plot_training_curve(self):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(self.train_losses, label="Train Loss")
        ax.plot(self.val_losses,   label="Val Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss (normalised scale)")
        ax.set_title("Transformer Training Curve")
        ax.legend()
        plt.tight_layout()
        return fig

    def __repr__(self):
        return (
            f"TransformerModel(d_model={self.d_model}, nhead={self.nhead}, "
            f"layers={self.num_layers}, train_time={self.train_time:.1f}s)"
        )


# ── Convenience wrapper ────────────────────────────────────────────────────────

def fit_and_forecast_transformer(
    area_series: pd.Series,
    test_start: pd.Timestamp = TEST_START,
    test_end: pd.Timestamp = TEST_END,
    verbose: bool = True,
    **kwargs,
) -> tuple[pd.Series, pd.Series, TransformerModel]:
    """
    Split, fit, and rolling-forecast in one call.

    Returns
    -------
    (test_series, forecast_series, fitted_model)
    """
    train = area_series[area_series.index < test_start]
    test  = area_series[(area_series.index >= test_start) & (area_series.index <= test_end)]

    if verbose:
        print(f"  Train: {len(train):,} | Test: {len(test):,}")

    model = TransformerModel(**kwargs)
    model.fit(train, verbose=verbose)
    forecast = model.rolling_forecast(test, verbose=verbose)
    return test, forecast, model
