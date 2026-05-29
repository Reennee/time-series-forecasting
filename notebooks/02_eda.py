# %% [markdown]
# # Task 2 – Exploratory Data Analysis & Data Characterisation
#
# This notebook produces all required EDA outputs for the Telecom Italia Milan
# mobile network traffic dataset.
#
# **Three target areas:**
# - Area A: highest total 2-month traffic (determined in notebook 01)
# - Area B: square\_id 4159
# - Area C: square\_id 4556

# %%
import sys
sys.path.insert(0, "..")

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # headless rendering; remove if running interactively

from src.data_loader import (
    load_processed,
    get_area_series,
    get_total_traffic_per_area,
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

# %% [markdown]
# ## 2.0 Load Data

# %%
df = load_processed()

# Load target areas identified in Task 1
target_areas_path = DATA_PROCESSED / "target_areas.json"
if target_areas_path.exists():
    target_areas = json.loads(target_areas_path.read_text())
else:
    from src.data_loader import get_target_areas
    target_areas = get_target_areas(df)

top_area = target_areas[0]
area_labels = {
    str(top_area): f"{top_area} (highest traffic)",
    "4159": "4159",
    "4556": "4556",
}
print(f"Target areas: {target_areas}")

# %% [markdown]
# ## 2.1 Probability Density Function of Total Traffic
#
# Each of the 10,000 areas contributes one sample: its total internet activity
# over the two-month period.

# %%
total_per_area = get_total_traffic_per_area(df)
print(f"Statistics across 10,000 areas:")
print(total_per_area.describe())

fig = plot_traffic_pdf(total_per_area)
plt.show()

# %% [markdown]
# **Interpretation:** The distribution is strongly right-skewed (heavy tail).
# The majority of areas (~70–80%) register very low traffic, while a small
# fraction of city-centre or transport-hub cells generate orders of magnitude
# more activity. This reflects the spatial heterogeneity of urban mobile usage:
# dense commercial and transit areas attract far more users than residential
# suburbs. The long tail is consistent with a power-law or log-normal
# distribution often observed in human activity patterns.

# %% [markdown]
# ## 2.2 Time Series Plots – First Two Weeks

# %%
series = {}
for area_id in target_areas:
    s = get_area_series(df, area_id)
    label = str(area_id)
    if area_id == top_area:
        label = f"{area_id} (top)"
    series[label] = s
    print(f"Area {area_id}: {len(s):,} intervals, "
          f"mean={s.mean():.2f}, max={s.max():.2f}, zeros={100*(s==0).mean():.1f}%")

fig = plot_area_timeseries(series, n_weeks=2)
plt.show()

# %% [markdown]
# **Interpretation:** All three areas exhibit clear **daily periodicity**,
# with traffic peaking in the afternoon/evening and dropping overnight —
# consistent with typical urban mobile usage patterns.  The highest-traffic
# area likely corresponds to the city centre (Piazza del Duomo region), showing
# more intense and spiky peaks, possibly driven by commuter and tourist activity.
# Area 4159 and 4556 show lower but still periodic activity, suggesting mixed
# residential/commercial use.  Weekend days tend to show later morning peaks
# and a different profile from weekdays, reflecting lifestyle differences.

# %% [markdown]
# ## 2.3 Stationarity Analysis – ADF Test & Rolling Statistics

# %%
adf_results = []
for area_id in target_areas:
    s = get_area_series(df, area_id)
    result = analyse_stationarity(s, area_label=str(area_id))
    adf_results.append(result)
    plt.show()

adf_df = pd.DataFrame(adf_results)[["area","adf_statistic","p_value","is_stationary"]]
print("\nADF Test Summary:")
print(adf_df.to_string(index=False))

# %% [markdown]
# **Interpretation:** The ADF test evaluates the null hypothesis of a unit root
# (non-stationarity) at α=0.05.  Mobile network traffic is typically
# weakly stationary in levels once periodicity is accounted for: the rolling mean
# oscillates around a stable long-run level (no clear upward or downward trend
# over two months), while the rolling standard deviation varies with the time of
# day.  A significant ADF result (p<0.05) suggests the series does not have a
# unit root, i.e., it is stationary in levels, which is consistent with ARMA
# modelling without differencing.

# %% [markdown]
# ## 2.4 Time Series Decomposition (Trend + Seasonal + Residual)

# %%
for area_id in target_areas:
    s = get_area_series(df, area_id)
    fig = decompose_timeseries(s, area_label=str(area_id))
    plt.show()

# %% [markdown]
# **Interpretation:** Seasonal decomposition (period=144, i.e., one day) reveals:
# - **Trend**: Mostly flat with minor fluctuations — no sustained growth or
#   decline over the two-month window.
# - **Seasonal**: A clear daily cycle with peaks in working hours and troughs
#   after midnight.  The amplitude varies by area, being larger in commercial zones.
# - **Residual**: Generally small relative to the seasonal component, with
#   occasional spikes corresponding to events or anomalies.
# Additive decomposition is appropriate because the seasonal amplitude is roughly
# constant regardless of the level.

# %% [markdown]
# ## 2.5 Autocorrelation (ACF) and Partial Autocorrelation (PACF)

# %%
for area_id in target_areas:
    s = get_area_series(df, area_id)
    fig = plot_acf_pacf(s, area_label=str(area_id))
    plt.show()

# %% [markdown]
# **Interpretation:**
# - **ACF**: Shows significant autocorrelation at lag 144 (1 day) and its
#   multiples (288, 432, …), confirming the dominant daily seasonality.
#   The slow decay between seasonal peaks suggests an AR component as well.
# - **PACF**: Cuts off after a few lags, indicating that the non-seasonal AR
#   order p is small (likely 1 or 2).  The partial autocorrelation at lag 144
#   is also significant, justifying the seasonal AR term P=1 in SARIMA.
# Together these plots guide the choice of SARIMA(1,0,1)(1,1,1)[144].

# %% [markdown]
# ## 2.6 Spatial Analysis – Traffic Heatmap

# %%
# Full two-month heatmap
fig = plot_spatial_heatmap(total_per_area,
                           title="Total Internet Traffic (Nov–Dec 2013)")
plt.show()

# %% [markdown]
# **Interpretation:** The heatmap reveals a strong spatial concentration of
# traffic in the city centre (central grid cells), with activity decaying
# towards the urban periphery.  This pattern is consistent with Milan's
# urban structure: the Duomo/CityLife commercial core and major transit hubs
# generate the highest CDR counts, while residential outer districts show
# markedly lower activity.  The anisotropy (brighter band near the city
# centre) may reflect the radial road/rail network converging on central Milan.

# %%
# Bonus: rush-hour vs. night heatmap comparison
rush_start  = pd.Timestamp("2013-11-04 07:00")
rush_end    = pd.Timestamp("2013-11-04 09:00")
night_start = pd.Timestamp("2013-11-04 01:00")
night_end   = pd.Timestamp("2013-11-04 03:00")

fig_rush  = plot_spatial_heatmap_period(df, rush_start, rush_end,
                                        title="Rush Hour Traffic (Mon 07:00–09:00)")
fig_night = plot_spatial_heatmap_period(df, night_start, night_end,
                                        title="Night Traffic (Mon 01:00–03:00)")
plt.show()

# %% [markdown]
# ## 2.7 Anomalies and Unusual Behaviour

# %%
for area_id in target_areas:
    s = get_area_series(df, area_id)
    fig = analyse_anomalies(s, area_label=str(area_id))
    plt.show()

# %% [markdown]
# **Interpretation:** Anomalies cluster around:
# - **New Year's Eve / Christmas period**: Sharp spikes as users send mass
#   messages and stream media simultaneously — a documented phenomenon in
#   CDR datasets.
# - **Football matches and concerts**: The top-traffic area (likely near the
#   San Siro stadium or Mediolanum Forum) shows isolated high spikes not
#   explained by the regular daily pattern.
# - **Early-morning drops**: Occasional intervals with near-zero traffic across
#   the dataset may indicate brief network outages or data collection gaps.

# %%
# Bonus: Hourly and day-of-week average profiles
fig = plot_average_profiles(series)
plt.show()

# %% [markdown]
# **Interpretation:** The hourly profile confirms a bimodal workday pattern
# (morning commute ~8–10 am, evening peak ~6–8 pm).  The weekday vs. weekend
# difference is apparent in the day-of-week profile: weekends shift peak
# activity by 1–2 hours later, reflecting leisure patterns.

print("Task 2 complete.")
