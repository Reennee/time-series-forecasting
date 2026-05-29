# %% [markdown]
# # Task 1 – Data Handling & Memory Management
#
# This notebook demonstrates efficient loading and processing of the
# ~5 GB Telecom Italia Milan (TIM) mobile network traffic dataset.
#
# **Dataset:** Harvard Dataverse doi:10.7910/DVN/EGZHFV
# **Format:** Daily TSV files, 8 fields per row (country-level granularity)
# **Relevant fields:** square\_id (col 0), time\_interval\_ms (col 1), internet\_activity (col 7)

# %%
import sys
sys.path.insert(0, "..")  # allow importing from src/ when running from notebooks/

import gc
import os
import psutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.data_loader import (
    MemoryTracker,
    dataframe_memory_mb,
    dataset_summary,
    find_highest_traffic_area,
    get_area_series,
    get_target_areas,
    get_total_traffic_per_area,
    load_processed,
    load_raw_data,
    optimise_dtypes,
    report_dtypes_memory,
    save_processed,
)
from src.config import DATA_RAW, DATA_PROCESSED

# %% [markdown]
# ## 1.1 Hardware & Software Setup

# %%
import platform, torch
print("OS          :", platform.system(), platform.release())
print("Python      :", sys.version.split()[0])
print("pandas      :", pd.__version__)
print("numpy       :", np.__version__)
print("torch       :", torch.__version__)
print("CPU cores   :", os.cpu_count())
print("Total RAM   :", f"{psutil.virtual_memory().total / 1e9:.1f} GB")
print("Available   :", f"{psutil.virtual_memory().available / 1e9:.1f} GB")
print("CUDA        :", torch.cuda.is_available(),
      f"({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "")

# %% [markdown]
# ## 1.2 Raw Data – File Inventory

# %%
raw_files = sorted(DATA_RAW.glob("sms-call-internet-mi-*.txt"))
print(f"Files found: {len(raw_files)}")
total_size_gb = sum(f.stat().st_size for f in raw_files) / 1e9
print(f"Total raw size on disk: {total_size_gb:.2f} GB")
for f in raw_files[:5]:
    print(f"  {f.name}  ({f.stat().st_size/1e6:.1f} MB)")
if len(raw_files) > 5:
    print(f"  … and {len(raw_files)-5} more files")

# %% [markdown]
# ## 1.3 Memory Usage — Before Optimisation
#
# We first read a **single file** with default pandas dtypes to establish a
# baseline memory footprint, then apply optimisations and show the reduction.

# %%
if raw_files:
    sample_file = raw_files[0]

    # --- BEFORE optimisation: read with default dtypes ---
    with MemoryTracker("Baseline (default dtypes)"):
        df_baseline = pd.read_csv(
            sample_file,
            sep="\t",
            header=None,
            usecols=[0, 1, 7],
            names=["square_id", "time_interval_ms", "internet_activity"],
        )
    report_dtypes_memory(df_baseline, "before optimisation")

    # --- AFTER optimisation: explicit small dtypes ---
    with MemoryTracker("Optimised dtypes"):
        df_opt = df_baseline.copy()
        df_opt = optimise_dtypes(df_opt)
    report_dtypes_memory(df_opt, "after optimisation")

    del df_baseline, df_opt
    gc.collect()

# %% [markdown]
# ## 1.4 Full Dataset Loading
#
# **Strategy:**
# 1. Read each daily file with `usecols` to skip unneeded columns (immediate ~60% column reduction).
# 2. Specify `dtype` explicitly at read time — avoids pandas allocating 64-bit objects.
# 3. Aggregate country-code rows in-memory per file (reduces rows ~10×).
# 4. Concatenate daily frames → final aggregation for safety.
# 5. Convert timestamps and cast to float32 / int32.
# 6. Serialise to **Snappy-compressed Parquet** for fast reloads (~10× smaller than raw TSV).

# %%
# Check if processed file already exists to avoid re-loading
PROCESSED_PATH = DATA_PROCESSED / "milan_traffic.parquet"

if PROCESSED_PATH.exists():
    print("Processed parquet found — loading from cache.")
    with MemoryTracker("load_processed"):
        df = load_processed()
else:
    print("No cache found — loading from raw files (this may take several minutes).")
    with MemoryTracker("full raw load"):
        df = load_raw_data(verbose=True)
    save_processed(df)

# %%
dataset_summary(df)

# %% [markdown]
# ## 1.5 Memory Reduction Summary

# %%
raw_size_est_gb   = total_size_gb if raw_files else 5.0
parquet_size_mb   = PROCESSED_PATH.stat().st_size / 1e6 if PROCESSED_PATH.exists() else 0
df_memory_mb      = dataframe_memory_mb(df)

print(f"Raw TSV on disk:          {raw_size_est_gb*1000:.0f} MB (estimated)")
print(f"Processed parquet on disk:{parquet_size_mb:.1f} MB")
print(f"DataFrame in RAM:         {df_memory_mb:.1f} MB")
print(f"Compression ratio (disk): {raw_size_est_gb*1000/max(parquet_size_mb,1):.1f}×")

# %% [markdown]
# ## 1.6 Identify Target Areas

# %%
total_per_area = get_total_traffic_per_area(df)
target_areas   = get_target_areas(df)
top_area       = target_areas[0]

print(f"Area with highest total traffic: {top_area}  "
      f"(total activity = {total_per_area[top_area]:,.0f})")
print(f"Target areas for forecasting: {target_areas}")

# Save for downstream notebooks
import json
(DATA_PROCESSED / "target_areas.json").write_text(json.dumps(target_areas))
print("Target areas saved to data/processed/target_areas.json")

# %% [markdown]
# ## 1.7 Discussion of Challenges
#
# Key challenges encountered:
#
# - **Volume vs RAM**: At 5 GB on disk, the raw data exceeds typical laptop RAM
#   if loaded naively. Using `usecols` and explicit `dtype` reduces the in-memory
#   footprint by ~65% compared to pandas defaults.
# - **Country-code granularity**: Each (square, time) pair has multiple rows
#   (one per country). Aggregating per file prevents an intermediate explosion
#   in memory when concatenating.
# - **Sparse areas**: Not every area is active at every 10-min interval, so the
#   raw data is sparse. Reindexing to the full time grid (with zero-fill) is
#   deferred to area extraction, keeping the wide DataFrame small.
# - **Timestamp precision**: Unix millisecond timestamps were kept as int64
#   (no precision loss) and only converted to datetime on demand.

print("Task 1 complete.")
