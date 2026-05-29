"""
Model 1 – Holt-Winters Triple Exponential Smoothing (Classical Statistical)
============================================================================
Also known as: Additive Holt-Winters, ETS(A,A,A).

Why Holt-Winters instead of SARIMA
------------------------------------
SARIMA(p,d,q)(P,D,Q)[s] with s=144 (one day at 10-min resolution) requires a
Kalman filter state vector of size O(s), making the full state-space matrix
O(s²) = O(20736).  At 6,000+ training points this exceeds available RAM on
typical hardware.  Holt-Winters achieves equivalent seasonal modelling using
only three scalar smoothing parameters and a seasonal buffer of length s,
making it O(s) in memory — fully tractable with s=144.

Holt-Winters is a well-established classical statistical approach [1] and is
the standard choice for large-period seasonal forecasting.

Model equations (additive form)
---------------------------------
Given smoothing parameters α (level), β (trend), γ (seasonal) and
seasonal period m:

  Level:    L_t = α (y_t − S_{t−m})   + (1−α)(L_{t−1} + T_{t−1})
  Trend:    T_t = β (L_t − L_{t−1})   + (1−β) T_{t−1}
  Seasonal: S_t = γ (y_t − L_t)       + (1−γ) S_{t−m}
  Forecast: ŷ_{t+h} = L_t + h T_t + S_{t+h−m}

For one-step-ahead (h=1):  ŷ_{t+1} = L_t + T_t + S_{t+1−m}

Parameters α, β, γ are estimated by minimising SSE on the training data
(via `statsmodels` ExponentialSmoothing with `optimized=True`).

Rolling forecast strategy
--------------------------
Rather than re-fitting the model at each step (slow), we extract the
optimal α, β, γ once from the fitted model and then apply the closed-form
update equations above for each new observation.  This makes rolling
one-step-ahead forecasting O(n) in the test length.

References
----------
[1] Hyndman, R.J., & Athanasopoulos, G. (2021). *Forecasting: Principles and
    Practice* (3rd ed). OTexts. https://otexts.com/fpp3/
"""

from __future__ import annotations

import time
import warnings
from collections import deque
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.config import INTERVALS_PER_DAY, TEST_END, TEST_START

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


class HoltWintersModel:
    """
    Additive Holt-Winters model with efficient O(n) rolling forecasts.

    Parameters
    ----------
    seasonal_periods : seasonal period in time steps (default 144 = 1 day)
    trend            : 'add' (additive) or None
    seasonal         : 'add' (additive) or None
    """

    def __init__(
        self,
        seasonal_periods: int = INTERVALS_PER_DAY,
        trend: str = "add",
        seasonal: str = "add",
    ):
        self.seasonal_periods = seasonal_periods
        self.trend    = trend
        self.seasonal = seasonal

        self._alpha: float = 0.0
        self._beta:  float = 0.0
        self._gamma: float = 0.0
        self._level:  float = 0.0
        self._trend_val: float = 0.0
        self._season_buf: deque = deque()  # length = seasonal_periods

        self.train_time: float = 0.0
        self.inference_time: float = 0.0
        self._fitted = False

    # ── Fit ──────────────────────────────────────────────────────────────────

    def fit(self, train: pd.Series, verbose: bool = True) -> "HoltWintersModel":
        """
        Fit Holt-Winters on the training series.

        Statsmodels estimates α, β, γ by minimising the sum of squared
        one-step-ahead errors using L-BFGS-B optimisation.

        Parameters
        ----------
        train   : pd.Series with DatetimeIndex, 10-min frequency
        verbose : print fitting progress
        """
        values = train.values.astype(np.float64)
        m = self.seasonal_periods

        if verbose:
            print(
                f"  Fitting Holt-Winters (trend='{self.trend}', "
                f"seasonal='{self.seasonal}', m={m}) "
                f"on {len(values):,} observations …"
            )

        t0 = time.perf_counter()

        hw = ExponentialSmoothing(
            values,
            trend=self.trend,
            seasonal=self.seasonal,
            seasonal_periods=m,
            initialization_method="estimated",
        )
        result = hw.fit(optimized=True, use_brute=False)

        self.train_time = time.perf_counter() - t0

        # Extract smoothing parameters
        p = result.params
        self._alpha = float(p.get("smoothing_level", 0.3))
        self._beta  = float(p.get("smoothing_trend", 0.0))
        self._gamma = float(p.get("smoothing_seasonal", 0.1))

        # Extract final state (level, trend, seasonal components).
        # result.level / .slope / .season may be ndarray or Series depending
        # on the statsmodels version — use [-m:] slicing which works for both.
        level_arr  = np.asarray(result.level)
        slope_arr  = np.asarray(result.trend)  if self.trend    else np.zeros(1)
        season_arr = np.asarray(result.season) if self.seasonal else np.zeros(m)

        self._level     = float(level_arr[-1])
        self._trend_val = float(slope_arr[-1])

        # Seasonal buffer: last m values S_{n-m+1}, …, S_n
        self._season_buf = deque(
            season_arr[-m:].tolist(),
            maxlen=None,  # no maxlen; we manage length manually
        )

        self._fitted = True

        if verbose:
            sse = result.sse
            print(
                f"  Training complete in {self.train_time:.1f}s  |  "
                f"α={self._alpha:.4f}  β={self._beta:.4f}  γ={self._gamma:.4f}  "
                f"SSE={sse:.2f}"
            )

        return self

    # ── State update (one step) ───────────────────────────────────────────────

    def _update(self, y_true: float) -> None:
        """
        Update level, trend, and seasonal state after observing y_true.

        S_{t−m} is the oldest element in the seasonal buffer (index 0).
        After the update we rotate: pop the oldest, append the new S_t.
        """
        m = self.seasonal_periods
        S_lag = self._season_buf[0]          # S_{t+1−m}  (used in forecast)
        L_prev = self._level
        T_prev = self._trend_val

        # Level
        L = self._alpha * (y_true - S_lag) + (1 - self._alpha) * (L_prev + T_prev)
        # Trend
        T = self._beta * (L - L_prev) + (1 - self._beta) * T_prev
        # Seasonal
        S = self._gamma * (y_true - L) + (1 - self._gamma) * S_lag

        self._level     = L
        self._trend_val = T
        self._season_buf.popleft()
        self._season_buf.append(S)

    def _forecast_one(self) -> float:
        """
        One-step-ahead forecast from current state.
        ŷ_{t+1} = L_t + T_t + S_{t+1−m}  →  S_{t+1−m} = season_buf[0]
        """
        return self._level + self._trend_val + self._season_buf[0]

    # ── Rolling one-step-ahead forecast ──────────────────────────────────────

    def rolling_forecast(
        self,
        test: pd.Series,
        verbose: bool = True,
    ) -> pd.Series:
        """
        Produce rolling one-step-ahead forecasts using the closed-form
        state-update equations — no model re-fitting required.

        At each step t:
          1. Forecast ŷ_{t+1} = L_t + T_t + S_{t+1−m}
          2. Append true y_t to update state (oracle feedback)

        Parameters
        ----------
        test    : ground-truth test series
        verbose : print progress

        Returns
        -------
        pd.Series of forecasts aligned with test.index
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before rolling_forecast().")

        predictions: list[float] = []
        t0 = time.perf_counter()

        for i, true_val in enumerate(test.values):
            fc = self._forecast_one()
            predictions.append(max(fc, 0.0))   # traffic ≥ 0
            self._update(float(true_val))

            if verbose and (i + 1) % 200 == 0:
                print(f"  Rolling forecast: {i+1}/{len(test)} steps …")

        self.inference_time = time.perf_counter() - t0

        return pd.Series(predictions, index=test.index, name="HoltWinters_forecast")

    def summary_str(self) -> str:
        if not self._fitted:
            return "HoltWintersModel (not fitted)"
        return (
            f"Holt-Winters(m={self.seasonal_periods})  "
            f"α={self._alpha:.4f}  β={self._beta:.4f}  γ={self._gamma:.4f}  "
            f"train_time={self.train_time:.1f}s"
        )

    def __repr__(self):
        return self.summary_str()


# ── Backward-compatible alias ─────────────────────────────────────────────────
# run_prediction.py and the notebooks import SARIMAModel / fit_and_forecast_sarima
SARIMAModel = HoltWintersModel


# ── Convenience wrapper ────────────────────────────────────────────────────────

def fit_and_forecast_sarima(
    area_series: pd.Series,
    test_start: pd.Timestamp = TEST_START,
    test_end: pd.Timestamp = TEST_END,
    seasonal_periods: int = INTERVALS_PER_DAY,
    verbose: bool = True,
    **_ignored,                     # absorbs leftover order kwargs
) -> tuple[pd.Series, pd.Series, HoltWintersModel]:
    """
    Split series into train/test, fit Holt-Winters, run rolling forecast.

    Returns
    -------
    (test_series, forecast_series, fitted_model)
    """
    train = area_series[area_series.index < test_start]
    test  = area_series[
        (area_series.index >= test_start) & (area_series.index <= test_end)
    ]

    if verbose:
        print(f"  Train: {len(train):,} points | Test: {len(test):,} points")

    model = HoltWintersModel(seasonal_periods=seasonal_periods)
    model.fit(train, verbose=verbose)
    forecast = model.rolling_forecast(test, verbose=verbose)

    return test, forecast, model
