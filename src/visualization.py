"""
Task 3 visualisation utilities.
Generates the 9 prediction plots (3 models × 3 areas) and training curves.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
    }
)

MODEL_COLOURS = {
    "HoltWinters": "#E53935",
    "SARIMA":      "#E53935",   # backward-compatible alias
    "LSTM":        "#1E88E5",
    "Transformer": "#43A047",
}
TRUE_COLOUR = "#37474F"


def _save(fig: plt.Figure, name: str) -> None:
    path = FIGURES / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"  Saved {path}")


# ── Per-model × per-area prediction plot ─────────────────────────────────────

def plot_forecast(
    y_true: pd.Series,
    forecasts: dict[str, pd.Series],
    area_label: str,
    metrics_df: pd.DataFrame | None = None,
) -> plt.Figure:
    """
    Overlay original and predicted traffic for one area, all models.

    Parameters
    ----------
    y_true      : ground-truth test series (DatetimeIndex)
    forecasts   : {model_name: forecast_series}
    area_label  : used in title and filename
    metrics_df  : optional DataFrame from evaluate_all() to annotate RMSE
    """
    n_models = len(forecasts)
    fig, axes = plt.subplots(n_models, 1, figsize=(14, 4 * n_models), sharex=True)
    if n_models == 1:
        axes = [axes]

    for ax, (name, fc) in zip(axes, forecasts.items()):
        colour = MODEL_COLOURS.get(name, "#7B1FA2")
        ax.plot(y_true.index, y_true.values, color=TRUE_COLOUR, linewidth=1.2,
                label="Actual", alpha=0.85)
        ax.plot(fc.index, fc.values, color=colour, linewidth=1.2,
                label=f"{name} forecast", linestyle="--", alpha=0.9)

        subtitle = f"{name}"
        if metrics_df is not None and name in metrics_df.index:
            r = metrics_df.loc[name]
            subtitle += (f"  |  MAE={r['MAE']:.2f}  "
                         f"MAPE={r['MAPE']:.2f}%  RMSE={r['RMSE']:.2f}")
        ax.set_title(subtitle, fontsize=11)
        ax.set_ylabel("Internet Activity", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.set_xlim(y_true.index[0], y_true.index[-1])
        ax.legend(fontsize=9, loc="upper left")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

    fig.suptitle(f"One-Step-Ahead Forecasts – Area {area_label} (Dec 16–22)",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    _save(fig, f"task3_forecast_area{area_label}")
    return fig


def plot_forecast_per_model(
    y_true: pd.Series,
    forecasts: dict[str, pd.Series],
    area_label: str,
    metrics_df: pd.DataFrame | None = None,
) -> list[plt.Figure]:
    """
    Create one figure per model (one row per area within each figure).
    Returns a list of 3 figures (one per model), each showing one area.
    This gives the "9 plots" required by the assignment when called 3× per model.
    """
    figures = []
    for name, fc in forecasts.items():
        colour = MODEL_COLOURS.get(name, "#7B1FA2")
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.plot(y_true.index, y_true.values, color=TRUE_COLOUR, linewidth=1.2,
                label="Actual", alpha=0.85)
        ax.plot(fc.index, fc.values, color=colour, linewidth=1.2,
                label=f"{name}", linestyle="--", alpha=0.9)

        title = f"{name} – Area {area_label} (Dec 16–22)"
        if metrics_df is not None and name in metrics_df.index:
            r = metrics_df.loc[name]
            title += (f"\nMAE={r['MAE']:.2f}  MAPE={r['MAPE']:.2f}%  "
                      f"RMSE={r['RMSE']:.2f}")
        ax.set_title(title, fontsize=12)
        ax.set_ylabel("Internet Activity", fontsize=11)
        ax.set_xlabel("Date", fontsize=11)
        ax.set_ylim(bottom=0)
        ax.set_xlim(y_true.index[0], y_true.index[-1])
        ax.legend(fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
        plt.tight_layout()
        _save(fig, f"task3_{name.lower()}_area{area_label}")
        figures.append(fig)
    return figures


# ── Comparative error bar chart ───────────────────────────────────────────────

def plot_metric_comparison(
    results: dict[str, pd.DataFrame],
    metric: str = "RMSE",
) -> plt.Figure:
    """
    Bar chart comparing *metric* across all areas and models.

    Parameters
    ----------
    results : {area_label: metrics_df from evaluate_all()}
    metric  : 'MAE', 'MAPE', or 'RMSE'
    """
    areas  = list(results.keys())
    models = list(next(iter(results.values())).index)
    x      = np.arange(len(areas))
    width  = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, model in enumerate(models):
        vals = [results[a].loc[model, metric] for a in areas]
        ax.bar(x + i * width, vals, width, label=model,
               color=list(MODEL_COLOURS.values())[i], alpha=0.85)

    ax.set_xticks(x + width)
    ax.set_xticklabels([f"Area {a}" for a in areas])
    ax.set_ylabel(metric)
    ax.set_title(f"Model Comparison – {metric}", fontsize=13)
    ax.legend()
    plt.tight_layout()
    _save(fig, f"task3_comparison_{metric.lower()}")
    return fig


# ── Training curve ────────────────────────────────────────────────────────────

def plot_training_curves(
    models: dict[str, object],
) -> plt.Figure:
    """
    Plot train/val loss curves for all neural models side-by-side.

    Parameters
    ----------
    models : {name: fitted model object with .train_losses and .val_losses}
    """
    nn_models = {
        n: m for n, m in models.items()
        if hasattr(m, "train_losses") and len(m.train_losses) > 0
    }
    if not nn_models:
        return None

    fig, axes = plt.subplots(1, len(nn_models), figsize=(7 * len(nn_models), 4))
    if len(nn_models) == 1:
        axes = [axes]

    for ax, (name, m) in zip(axes, nn_models.items()):
        colour = MODEL_COLOURS.get(name, "#7B1FA2")
        ax.plot(m.train_losses, label="Train", color=colour, linewidth=1.5)
        ax.plot(m.val_losses,   label="Val",   color=colour, linewidth=1.5,
                linestyle="--")
        ax.set_title(f"{name} – Training Curve", fontsize=12)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss (normalised)")
        ax.legend(fontsize=10)

    plt.tight_layout()
    _save(fig, "task3_training_curves")
    return fig


# ── Failure analysis plot ─────────────────────────────────────────────────────

def plot_failure_analysis(
    y_true: pd.Series,
    forecasts: dict[str, pd.Series],
    area_label: str,
    highlight_start: pd.Timestamp | None = None,
    highlight_end: pd.Timestamp | None = None,
) -> plt.Figure:
    """
    Overlay all model forecasts and highlight a failure window.

    Parameters
    ----------
    highlight_start, highlight_end : timestamps to shade a failure region
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(y_true.index, y_true.values, color=TRUE_COLOUR, linewidth=1.4,
            label="Actual", alpha=0.9, zorder=3)

    for name, fc in forecasts.items():
        colour = MODEL_COLOURS.get(name, "#7B1FA2")
        ax.plot(fc.index, fc.values, color=colour, linewidth=1.1,
                linestyle="--", label=name, alpha=0.8)

    if highlight_start and highlight_end:
        ax.axvspan(highlight_start, highlight_end, alpha=0.15, color="#FF5722",
                   label="Failure window")

    ax.set_title(f"Failure Analysis – Area {area_label} (Dec 16–22)", fontsize=13)
    ax.set_ylabel("Internet Activity")
    ax.set_xlabel("Date")
    ax.set_ylim(bottom=0)
    ax.set_xlim(y_true.index[0], y_true.index[-1])
    ax.legend(fontsize=9, loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
    plt.tight_layout()
    _save(fig, f"task3_failure_area{area_label}")
    return fig
