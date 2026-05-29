"""
Evaluation metrics and timing utilities for Task 3.

Metrics implemented
-------------------
MAE  – Mean Absolute Error        : average |y - ŷ|
MAPE – Mean Absolute % Error      : 100 × mean |y - ŷ| / max(|y|, ε)
RMSE – Root Mean Squared Error    : √(mean (y - ŷ)²)

All three are scale-sensitive (MAE/RMSE in original traffic units, MAPE
in percent), which allows comparing models both in absolute and relative
terms.  RMSE penalises large errors more than MAE, making it sensitive to
spikes.  MAPE is unit-free but undefined when y = 0, so we guard with a
small epsilon.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd


# ── Core metrics ──────────────────────────────────────────────────────────────

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1.0) -> float:
    """
    Mean Absolute Percentage Error (%).

    A floor of *eps* is applied to the denominator to avoid division by zero
    in low-traffic intervals.  The default eps=1.0 CDR corresponds to
    essentially no traffic.
    """
    denom = np.maximum(np.abs(y_true), eps)
    return float(100.0 * np.mean(np.abs(y_true - y_pred) / denom))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def evaluate(
    y_true: pd.Series,
    y_pred: pd.Series,
    model_name: str = "",
) -> dict:
    """
    Compute MAE, MAPE, and RMSE for a single (true, forecast) pair.

    Parameters
    ----------
    y_true      : ground-truth test series
    y_pred      : forecast series (aligned index)
    model_name  : string tag added to the result dict

    Returns
    -------
    dict with keys: model, MAE, MAPE, RMSE
    """
    yt = y_true.values.astype(np.float64)
    yp = y_pred.values.astype(np.float64)

    return {
        "model": model_name,
        "MAE":  round(mae(yt, yp), 4),
        "MAPE": round(mape(yt, yp), 4),
        "RMSE": round(rmse(yt, yp), 4),
    }


def evaluate_all(
    y_true: pd.Series,
    forecasts: dict[str, pd.Series],
) -> pd.DataFrame:
    """
    Evaluate multiple models for one area.

    Parameters
    ----------
    y_true    : ground-truth test series
    forecasts : {model_name: forecast_series}

    Returns
    -------
    pd.DataFrame with columns [model, MAE, MAPE, RMSE]
    """
    rows = [evaluate(y_true, fc, name) for name, fc in forecasts.items()]
    return pd.DataFrame(rows).set_index("model")


# ── Timing utilities ──────────────────────────────────────────────────────────

class Timer:
    """Context-manager timer that stores elapsed time in seconds."""

    def __init__(self, label: str = ""):
        self.label   = label
        self.elapsed = 0.0

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._t0
        if self.label:
            print(f"  [{self.label}]  {self.elapsed:.3f}s")


def time_function(fn: Callable, *args, n_runs: int = 1, **kwargs):
    """
    Time a callable *n_runs* times and return (result, mean_elapsed_s).
    Useful for measuring inference latency.
    """
    times = []
    result = None
    for _ in range(n_runs):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    return result, float(np.mean(times))


# ── Results formatting ────────────────────────────────────────────────────────

def print_results_table(results_df: pd.DataFrame, area_label: str) -> None:
    """Pretty-print the evaluation table for one area."""
    print(f"\n{'='*55}")
    print(f"  Performance – Area {area_label}")
    print(f"{'='*55}")
    print(results_df.to_string(float_format="{:.4f}".format))
    print(f"{'='*55}\n")


def compile_timing_table(
    models: dict[str, object],
) -> pd.DataFrame:
    """
    Build a timing summary table from fitted model objects.

    Each model must have .train_time and .inference_time attributes.

    Parameters
    ----------
    models : {name: model_object}
    """
    rows = []
    for name, m in models.items():
        rows.append({
            "Model":             name,
            "Train Time (s)":    round(getattr(m, "train_time",     0.0), 2),
            "Inference Time (s)": round(getattr(m, "inference_time", 0.0), 2),
        })
    return pd.DataFrame(rows).set_index("Model")
