#!/usr/bin/env python3
"""
run_eda.py – Generate all Task 1 & Task 2 figures
===================================================
Run this once after the parquet cache exists.
Saves all figures to reports/figures/.

Usage
-----
  python3 run_eda.py
"""

import json
import sys
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")   # non-interactive backend

import pandas as pd

from src.data_loader import (
    load_processed,
    get_area_series,
    get_total_traffic_per_area,
    get_target_areas,
    dataset_summary,
    dataframe_memory_mb,
    MemoryTracker,
)
from src.eda import (
    plot_traffic_pdf,
    plot_area_timeseries,
    analyse_stationarity,
    decompose_timeseries,
    plot_acf_pacf,
    plot_spatial_heatmap,
    plot_spatial_heatmap_period,
    analyse_anomalies,
    plot_average_profiles,
)
from src.config import DATA_PROCESSED, FIGURES

# ── Load data ────────────────────────────────────────────────────────────────
print("Loading processed dataset …")
with MemoryTracker("load"):
    df = load_processed()

dataset_summary(df)

# ── Target areas ─────────────────────────────────────────────────────────────
target_path = DATA_PROCESSED / "target_areas.json"
if target_path.exists():
    target_areas = json.loads(target_path.read_text())
else:
    target_areas = get_target_areas(df)
    target_path.write_text(json.dumps(target_areas))

top_area = target_areas[0]
print(f"\nTarget areas: {target_areas}  (top traffic area: {top_area})")

# ── Build area series ─────────────────────────────────────────────────────────
series = {}
for area_id in target_areas:
    s = get_area_series(df, area_id)
    label = f"{area_id} (top)" if area_id == top_area else str(area_id)
    series[label] = s
    print(f"  Area {area_id}: {len(s):,} intervals | "
          f"mean={s.mean():.1f} | max={s.max():.1f} | "
          f"zero%={100*(s==0).mean():.1f}%")

# ── Task 2-I: Traffic PDF ─────────────────────────────────────────────────────
print("\n[Task 2-I] Traffic PDF …")
total_per_area = get_total_traffic_per_area(df)
plot_traffic_pdf(total_per_area)

# ── Task 2-II: Time series – first 2 weeks ────────────────────────────────────
print("[Task 2-II] Area time series …")
plot_area_timeseries(series, n_weeks=2)

# ── Task 2-III: Stationarity ─────────────────────────────────────────────────
print("[Task 2-III] Stationarity analysis …")
for area_id in target_areas:
    s = get_area_series(df, area_id)
    analyse_stationarity(s, area_label=str(area_id))

# ── Task 2-IV: Decomposition ─────────────────────────────────────────────────
print("[Task 2-IV] Decomposition …")
for area_id in target_areas:
    s = get_area_series(df, area_id)
    decompose_timeseries(s, area_label=str(area_id))

# ── Task 2-V: ACF / PACF ─────────────────────────────────────────────────────
print("[Task 2-V] ACF / PACF …")
for area_id in target_areas:
    s = get_area_series(df, area_id)
    plot_acf_pacf(s, area_label=str(area_id))

# ── Task 2-VI: Spatial heatmap ────────────────────────────────────────────────
print("[Task 2-VI] Spatial heatmap …")
plot_spatial_heatmap(total_per_area, title="Total Internet Traffic (Nov–Dec 2013)")

# Rush-hour vs night comparison
rush_start  = pd.Timestamp("2013-11-04 07:00")
rush_end    = pd.Timestamp("2013-11-04 09:00")
night_start = pd.Timestamp("2013-11-04 01:00")
night_end   = pd.Timestamp("2013-11-04 03:00")
plot_spatial_heatmap_period(df, rush_start, rush_end,
                            title="Rush Hour Traffic (Mon 07:00–09:00)")
plot_spatial_heatmap_period(df, night_start, night_end,
                            title="Night Traffic (Mon 01:00–03:00)")

# ── Task 2-VII: Anomalies ─────────────────────────────────────────────────────
print("[Task 2-VII] Anomaly detection …")
for area_id in target_areas:
    s = get_area_series(df, area_id)
    analyse_anomalies(s, area_label=str(area_id))

# ── Bonus: hourly & day-of-week profiles ──────────────────────────────────────
print("[Bonus] Average profiles …")
plot_average_profiles(series)

print(f"\nAll Task 2 figures saved to {FIGURES}/")
print("Done.")
