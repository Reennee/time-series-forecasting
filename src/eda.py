"""
Task 2 – Exploratory Data Analysis & Data Characterisation
===========================================================
All plotting and statistical-analysis functions used in notebook 02_eda.py.
Each function is self-contained: pass it the required pandas objects and it
saves a figure to FIGURES/ and returns the matplotlib Figure so the notebook
can display it inline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

from src.config import FIGURES, INTERVALS_PER_DAY, INTERVALS_PER_WEEK

# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
    }
)
PALETTE = ["#2196F3", "#FF5722", "#4CAF50"]


def _save(fig: plt.Figure, name: str) -> None:
    path = FIGURES / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"  Saved {path}")


# ── Task 2-I: PDF of total traffic ───────────────────────────────────────────

def plot_traffic_pdf(total_per_area: pd.Series) -> plt.Figure:
    """
    Plot the probability density function (KDE + histogram) of total two-month
    internet activity across all 10,000 geographical areas.

    Parameters
    ----------
    total_per_area : Series indexed by square_id with total internet_activity
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    # Histogram (density normalised)
    ax.hist(
        total_per_area.values,
        bins=80,
        density=True,
        color="#90CAF9",
        edgecolor="white",
        linewidth=0.4,
        alpha=0.8,
        label="Histogram",
    )

    # KDE overlay
    kde = stats.gaussian_kde(total_per_area.values)
    x = np.linspace(total_per_area.min(), total_per_area.max(), 500)
    ax.plot(x, kde(x), color="#1565C0", linewidth=2, label="KDE")

    # Percentile markers
    for p, ls in [(50, "--"), (90, ":"), (99, "-.")]:
        v = np.percentile(total_per_area.values, p)
        ax.axvline(v, linestyle=ls, color="#E53935", linewidth=1.2,
                   label=f"P{p} = {v:,.0f}")

    ax.set_xlabel("Total Internet Activity (CDR count, 2 months)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("PDF of Total Mobile Internet Traffic across 10,000 Areas", fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()
    _save(fig, "task2_1_traffic_pdf")
    return fig


# ── Task 2-II: Time series for the three target areas ────────────────────────

def plot_area_timeseries(
    series_dict: dict[str, pd.Series],
    n_weeks: int = 2,
) -> plt.Figure:
    """
    Plot the first *n_weeks* weeks of traffic for each area in *series_dict*.

    Parameters
    ----------
    series_dict : {label: pd.Series with DatetimeIndex}
    n_weeks     : number of weeks to show (default 2)
    """
    cutoff = pd.Timedelta(weeks=n_weeks)
    fig, axes = plt.subplots(len(series_dict), 1, figsize=(14, 4 * len(series_dict)),
                             sharex=False)
    if len(series_dict) == 1:
        axes = [axes]

    for ax, (label, s), colour in zip(axes, series_dict.items(), PALETTE):
        window = s[s.index < s.index[0] + cutoff]
        ax.plot(window.index, window.values, linewidth=0.8, color=colour, alpha=0.9)
        ax.set_title(f"Area {label} – first {n_weeks} weeks", fontsize=12)
        ax.set_ylabel("Internet Activity", fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

    fig.suptitle("Network Traffic Time Series – First Two Weeks", fontsize=14, y=1.01)
    plt.tight_layout()
    _save(fig, "task2_2_area_timeseries")
    return fig


# ── Task 2-III: Stationarity analysis ────────────────────────────────────────

def analyse_stationarity(
    series: pd.Series,
    area_label: str,
    window: int = INTERVALS_PER_DAY,
) -> dict:
    """
    Compute rolling mean/std and the Augmented Dickey-Fuller test.

    Parameters
    ----------
    series      : time series for a single area
    area_label  : string used in plot title
    window      : rolling window size (default = 1 day = 144 steps)

    Returns
    -------
    dict with ADF test statistic, p-value, critical values, and verdict
    """
    roll_mean = series.rolling(window=window).mean()
    roll_std  = series.rolling(window=window).std()

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    axes[0].plot(series.index, series.values, alpha=0.5, linewidth=0.6,
                 color="#90CAF9", label="Original")
    axes[0].plot(roll_mean.index, roll_mean.values, color="#1565C0",
                 linewidth=1.5, label=f"Rolling Mean (window={window})")
    axes[0].set_ylabel("Internet Activity")
    axes[0].set_title(f"Rolling Statistics – Area {area_label}")
    axes[0].legend(fontsize=10)

    axes[1].plot(roll_std.index, roll_std.values, color="#E53935", linewidth=1.2)
    axes[1].set_ylabel("Rolling Std Dev")
    axes[1].set_xlabel("Date")

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

    plt.tight_layout()
    _save(fig, f"task2_3_stationarity_{area_label}")

    # ADF test (use at most 10,000 observations for speed)
    sample = series.dropna().values
    if len(sample) > 10_000:
        sample = sample[-10_000:]
    adf_result = adfuller(sample, autolag="AIC")

    result = {
        "area": area_label,
        "adf_statistic": adf_result[0],
        "p_value": adf_result[1],
        "used_lags": adf_result[2],
        "n_obs": adf_result[3],
        "critical_values": adf_result[4],
        "is_stationary": adf_result[1] < 0.05,
    }

    print(f"\n--- ADF Test: Area {area_label} ---")
    print(f"  Test statistic : {result['adf_statistic']:.4f}")
    print(f"  p-value        : {result['p_value']:.4e}")
    for k, v in result["critical_values"].items():
        print(f"  Critical ({k})  : {v:.4f}")
    verdict = "STATIONARY" if result["is_stationary"] else "NON-STATIONARY"
    print(f"  Verdict        : {verdict} (α=0.05)")

    return result


# ── Task 2-IV: Decomposition ─────────────────────────────────────────────────

def decompose_timeseries(
    series: pd.Series,
    area_label: str,
    period: int = INTERVALS_PER_DAY,
    model: str = "additive",
) -> plt.Figure:
    """
    Classical time series decomposition (trend + seasonal + residual).

    We use an additive model and a period of 144 (one day at 10-min resolution)
    to capture the dominant daily seasonality.

    Parameters
    ----------
    series      : complete time series for one area (no NaN)
    area_label  : label for the plot title
    period      : seasonal period in time steps (default 144 = 1 day)
    model       : 'additive' or 'multiplicative'
    """
    # Use a 4-week excerpt to keep decomposition fast and readable
    excerpt = series.iloc[: 4 * INTERVALS_PER_WEEK]
    decomp = seasonal_decompose(excerpt, model=model, period=period, extrapolate_trend="freq")

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    components = [
        ("Observed",  excerpt.values,        "#2196F3"),
        ("Trend",     decomp.trend.values,   "#FF5722"),
        ("Seasonal",  decomp.seasonal.values,"#4CAF50"),
        ("Residual",  decomp.resid.values,   "#9C27B0"),
    ]
    for ax, (title, data, colour) in zip(axes, components):
        ax.plot(excerpt.index, data, color=colour, linewidth=0.8)
        ax.set_ylabel(title, fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

    fig.suptitle(
        f"Time Series Decomposition – Area {area_label} (period={period} → 1 day)",
        fontsize=13,
    )
    plt.tight_layout()
    _save(fig, f"task2_4_decomposition_{area_label}")
    return fig


# ── Task 2-V: ACF / PACF ─────────────────────────────────────────────────────

def plot_acf_pacf(
    series: pd.Series,
    area_label: str,
    lags: int = 3 * INTERVALS_PER_DAY,
) -> plt.Figure:
    """
    Plot ACF and PACF for up to *lags* steps.

    We use a 2-week sample to keep computation fast while still revealing
    the dominant autocorrelation patterns (daily and weekly cycles).

    Parameters
    ----------
    series      : time series (complete, no NaN)
    area_label  : label for the plot title
    lags        : number of lags to display (default = 3 days × 144 = 432)
    """
    sample = series.iloc[: 2 * INTERVALS_PER_WEEK].values

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    plot_acf(sample, lags=lags, ax=axes[0], alpha=0.05,
             title=f"Autocorrelation (ACF) – Area {area_label}")
    plot_pacf(sample, lags=lags, ax=axes[1], alpha=0.05, method="ywm",
              title=f"Partial Autocorrelation (PACF) – Area {area_label}")

    for ax in axes:
        # Mark daily lag
        ax.axvline(INTERVALS_PER_DAY, color="#FF5722", linestyle="--",
                   linewidth=1.2, label="1-day lag (144)")
        ax.legend(fontsize=9)
        ax.set_xlabel("Lag (10-min intervals)")

    plt.tight_layout()
    _save(fig, f"task2_5_acf_pacf_{area_label}")
    return fig


# ── Task 2-VI: Spatial heatmap ───────────────────────────────────────────────

def plot_spatial_heatmap(
    total_per_area: pd.Series,
    title: str = "Total Internet Traffic (2 months)",
    save_name: str = "task2_6_spatial_heatmap",
) -> plt.Figure:
    """
    Render total internet activity as a 100×100 spatial heatmap of the Milan grid.

    The square IDs are numbered 1-10000, mapping to a (100,100) grid in
    row-major order: square 1 → cell (0,0), square 100 → cell (0,99),
    square 101 → cell (1,0), etc.

    Parameters
    ----------
    total_per_area : Series indexed by square_id (1-based)
    """
    grid = np.zeros((100, 100), dtype=np.float32)
    for sq_id, val in total_per_area.items():
        idx = int(sq_id) - 1
        row, col = divmod(idx, 100)
        if 0 <= row < 100 and 0 <= col < 100:
            grid[row, col] = val

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(
        grid,
        cmap="YlOrRd",
        origin="lower",
        aspect="equal",
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Total Internet Activity (CDR)", fontsize=11)

    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Column (East →)", fontsize=11)
    ax.set_ylabel("Row (North →)", fontsize=11)

    plt.tight_layout()
    _save(fig, save_name)
    return fig


def plot_spatial_heatmap_period(
    df: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    title: str = "Traffic – Custom Period",
) -> plt.Figure:
    """Spatial heatmap for a specific time window (e.g., rush hour)."""
    mask = (df["datetime"] >= start) & (df["datetime"] < end)
    total = df[mask].groupby("square_id")["internet_activity"].sum()
    safe_name = "task2_6_spatial_" + title.lower().split("(")[0].strip().replace(" ", "_")
    return plot_spatial_heatmap(total, title=title, save_name=safe_name)


# ── Task 2-VII: Anomaly detection ────────────────────────────────────────────

def analyse_anomalies(
    series: pd.Series,
    area_label: str,
    z_threshold: float = 3.5,
) -> plt.Figure:
    """
    Identify and plot anomalies using a modified Z-score approach.

    Points exceeding *z_threshold* standard deviations from the rolling
    median are flagged as anomalies.  This is more robust than a global
    Z-score for non-stationary data.

    Parameters
    ----------
    series       : complete time series
    area_label   : label for title
    z_threshold  : number of SDs beyond which a point is an anomaly
    """
    window = INTERVALS_PER_DAY  # rolling window = 1 day
    rolling_median = series.rolling(window=window, center=True).median()
    rolling_mad    = (series - rolling_median).abs().rolling(window=window, center=True).median()
    modified_z     = 0.6745 * (series - rolling_median) / (rolling_mad + 1e-9)
    anomalies      = series[modified_z.abs() > z_threshold]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(series.index, series.values, linewidth=0.7, color="#90CAF9", label="Traffic")
    ax.scatter(anomalies.index, anomalies.values, color="#E53935", zorder=5,
               s=20, label=f"Anomalies (|Z|>{z_threshold})", alpha=0.8)
    ax.set_title(f"Anomaly Detection – Area {area_label}", fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("Internet Activity")
    ax.legend(fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
    plt.tight_layout()
    _save(fig, f"task2_7_anomalies_{area_label}")

    print(f"  Area {area_label}: {len(anomalies)} anomalous intervals detected "
          f"({100*len(anomalies)/len(series):.2f}% of all intervals)")
    return fig


# ── Bonus: hourly and weekly average profiles ─────────────────────────────────

def plot_average_profiles(
    series_dict: dict[str, pd.Series],
) -> plt.Figure:
    """Plot mean activity by hour-of-day and day-of-week for each area."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for (label, s), colour in zip(series_dict.items(), PALETTE):
        hourly = s.groupby(s.index.hour).mean()
        weekly = s.groupby(s.index.dayofweek).mean()
        axes[0].plot(hourly.index, hourly.values, marker="o", markersize=4,
                     color=colour, label=f"Area {label}")
        axes[1].plot(weekly.index, weekly.values, marker="s", markersize=5,
                     color=colour, label=f"Area {label}")

    axes[0].set_title("Mean Traffic by Hour of Day", fontsize=12)
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("Average Internet Activity")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend(fontsize=9)

    axes[1].set_title("Mean Traffic by Day of Week", fontsize=12)
    axes[1].set_xlabel("Day (0=Mon, 6=Sun)")
    axes[1].set_ylabel("Average Internet Activity")
    axes[1].set_xticks(range(7))
    axes[1].set_xticklabels(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    _save(fig, "task2_bonus_profiles")
    return fig
