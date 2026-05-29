"""
Model 2 – LSTM (Long Short-Term Memory)
========================================
Neural network approach using PyTorch.

Architecture
------------
  Input  →  LSTM (2 layers, hidden=128, dropout=0.2)  →  Linear(1)

The input is a sliding window of the last LOOKBACK time steps (default
1008 = one week of 10-min intervals).  The final hidden state of the last
LSTM layer is passed through a linear projection to produce the one-step
forecast.

Why LSTM for this data
-----------------------
LSTMs are well-suited to sequences with both short-range and medium-range
temporal dependencies (the gating mechanism selectively retains relevant
history across hundreds of time steps).  Mobile traffic exhibits multi-day
patterns that standard ARIMA/SARIMA cannot capture without very large
seasonal orders.

Preprocessing
-------------
- Per-area Min-Max normalisation to [0, 1] (fitted on training split only).
- Sliding-window dataset: X[i] = series[i : i+L],  y[i] = series[i+L].
- Train/val split: 80/20 on the training data.
"""

from __future__ import annotations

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
    LSTM_BATCH,
    LSTM_DROPOUT,
    LSTM_EPOCHS,
    LSTM_HIDDEN,
    LSTM_LAYERS,
    LSTM_LR,
    LSTM_PATIENCE,
    RANDOM_SEED,
    TEST_END,
    TEST_START,
)

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── PyTorch Module ────────────────────────────────────────────────────────────

class _LSTMNet(nn.Module):
    """Encoder-style LSTM that outputs a single scalar forecast."""

    def __init__(self, hidden: int, n_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, 1)
        out, _ = self.lstm(x)          # out: (batch, seq_len, hidden)
        last = out[:, -1, :]           # take last time step
        return self.fc(last).squeeze(1)  # (batch,)


# ── Dataset helpers ───────────────────────────────────────────────────────────

def _make_sequences(values: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    """Create (X, y) sliding-window arrays from a 1-D time series."""
    X, y = [], []
    for i in range(len(values) - lookback):
        X.append(values[i : i + lookback])
        y.append(values[i + lookback])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr)


# ── Main LSTM class ───────────────────────────────────────────────────────────

class LSTMModel:
    """
    Sklearn-style wrapper around _LSTMNet.

    Parameters
    ----------
    lookback  : number of past steps used as input (default 1 week = 1008)
    hidden    : LSTM hidden size
    n_layers  : number of stacked LSTM layers
    dropout   : dropout probability between layers
    lr        : Adam learning rate
    epochs    : maximum training epochs
    batch     : mini-batch size
    patience  : early-stopping patience (epochs without val improvement)
    """

    def __init__(
        self,
        lookback: int = LOOKBACK,
        hidden: int = LSTM_HIDDEN,
        n_layers: int = LSTM_LAYERS,
        dropout: float = LSTM_DROPOUT,
        lr: float = LSTM_LR,
        epochs: int = LSTM_EPOCHS,
        batch: int = LSTM_BATCH,
        patience: int = LSTM_PATIENCE,
    ):
        self.lookback  = lookback
        self.hidden    = hidden
        self.n_layers  = n_layers
        self.dropout   = dropout
        self.lr        = lr
        self.epochs    = epochs
        self.batch     = batch
        self.patience  = patience

        self._net: Optional[_LSTMNet] = None
        self._scaler = MinMaxScaler(feature_range=(0, 1))
        self.train_time: float = 0.0
        self.inference_time: float = 0.0
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []

    # ── Fit ──────────────────────────────────────────────────────────────────

    def fit(self, train: pd.Series, verbose: bool = True) -> "LSTMModel":
        """
        Fit the LSTM on the training series.

        Parameters
        ----------
        train   : pd.Series, complete training time series (no NaN)
        verbose : print epoch losses
        """
        raw = train.values.reshape(-1, 1).astype(np.float32)
        scaled = self._scaler.fit_transform(raw).flatten()

        # Build sliding-window sequences
        X, y = _make_sequences(scaled, self.lookback)

        # Train / validation split (80/20 time-ordered)
        split = int(len(X) * 0.8)
        X_tr, X_val = X[:split], X[split:]
        y_tr, y_val = y[:split], y[split:]

        # DataLoaders  (shape: batch × seq_len × 1)
        def _loader(X_, y_, shuffle):
            ds = TensorDataset(
                _to_tensor(X_).unsqueeze(-1),
                _to_tensor(y_),
            )
            return DataLoader(ds, batch_size=self.batch, shuffle=shuffle)

        tr_loader  = _loader(X_tr, y_tr, shuffle=True)
        val_loader = _loader(X_val, y_val, shuffle=False)

        # Model, optimiser, loss
        self._net = _LSTMNet(self.hidden, self.n_layers, self.dropout).to(DEVICE)
        optimiser = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        best_val   = float("inf")
        best_state = None
        no_improve = 0

        if verbose:
            print(
                f"  Training LSTM (hidden={self.hidden}, layers={self.n_layers}, "
                f"lookback={self.lookback}) on {DEVICE} …"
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
                      f"train_loss={tr_loss:.6f}  val_loss={val_loss:.6f}")

            if no_improve >= self.patience:
                if verbose:
                    print(f"  Early stopping at epoch {epoch} (patience={self.patience})")
                break

        self.train_time = time.perf_counter() - t0
        if best_state is not None:
            self._net.load_state_dict(best_state)
        if verbose:
            print(f"  Training complete in {self.train_time:.1f}s")

        # Keep scaled training tail for rolling forecast initialisation
        self._scaled_train = scaled

        return self

    # ── Rolling one-step-ahead forecast ──────────────────────────────────────

    def rolling_forecast(
        self,
        test: pd.Series,
        verbose: bool = True,
    ) -> pd.Series:
        """
        Produce rolling one-step-ahead forecasts for the test period.

        At each step t:
          1. Build the input window from history[−lookback:].
          2. Forward pass → normalised forecast.
          3. Inverse-transform → original scale.
          4. Append true_value to history (oracle feedback).

        Parameters
        ----------
        test : pd.Series of ground-truth values for the test window
        """
        if self._net is None:
            raise RuntimeError("Call fit() before rolling_forecast().")

        self._net.eval()

        # History in normalised scale (train tail + running test values)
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

        # Inverse-transform predictions
        pred_arr = np.array(predictions_scaled, dtype=np.float32).reshape(-1, 1)
        predictions = self._scaler.inverse_transform(pred_arr).flatten()
        predictions = np.clip(predictions, 0, None)  # traffic ≥ 0

        return pd.Series(predictions, index=test.index, name="LSTM_forecast")

    def plot_training_curve(self) -> None:
        """Plot training and validation loss curves (call after fit)."""
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(self.train_losses, label="Train Loss")
        ax.plot(self.val_losses,   label="Val Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss (normalised scale)")
        ax.set_title("LSTM Training Curve")
        ax.legend()
        plt.tight_layout()
        return fig

    def __repr__(self):
        return (
            f"LSTMModel(lookback={self.lookback}, hidden={self.hidden}, "
            f"layers={self.n_layers}, train_time={self.train_time:.1f}s)"
        )


# ── Convenience wrapper ────────────────────────────────────────────────────────

def fit_and_forecast_lstm(
    area_series: pd.Series,
    test_start: pd.Timestamp = TEST_START,
    test_end: pd.Timestamp = TEST_END,
    verbose: bool = True,
    **kwargs,
) -> tuple[pd.Series, pd.Series, LSTMModel]:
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

    model = LSTMModel(**kwargs)
    model.fit(train, verbose=verbose)
    forecast = model.rolling_forecast(test, verbose=verbose)
    return test, forecast, model
