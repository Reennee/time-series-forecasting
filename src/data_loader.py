"""
Task 1 – Data Handling & Memory Management
==========================================
Efficient loading of the ~5 GB Telecom Italia Milan dataset with full
memory-usage tracking before and after each optimisation step.

Dataset layout (per file, tab-separated, no header):
  col 0: square_id          – integer 1-10000
  col 1: time_interval_ms   – Unix timestamp in milliseconds (end of 10-min window)
  col 2: country_code       – ISO country code (summed away; not needed)
  col 3-6: sms/call fields  – not used
  col 7: internet_activity  – CDR-based Internet activity proxy (float)

Each file covers one calendar day for all active (square, country) pairs.
Multiple rows exist per (square_id, time_interval) because each country code
is a separate row.  We aggregate (sum) internet_activity over country codes.
"""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import psutil

from src.config import (
    DATA_PROCESSED,
    DATA_RAW,
    DATASET_END,
    DATASET_START,
    INTERVAL_MINUTES,
    RAW_COLS,
    RAW_NAMES,
)


# ── Memory helpers ───────────────────────────────────────────────────────────

def _process_memory_mb() -> float:
    """Return current process RSS memory in MB."""
    return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2


class MemoryTracker:
    """Context manager that logs memory change around a code block."""

    def __init__(self, label: str = ""):
        self.label = label
        self._before: float = 0.0
        self.before_mb: float = 0.0
        self.after_mb: float = 0.0
        self.delta_mb: float = 0.0

    def __enter__(self):
        gc.collect()
        self._before = _process_memory_mb()
        self.before_mb = self._before
        return self

    def __exit__(self, *_):
        gc.collect()
        self.after_mb = _process_memory_mb()
        self.delta_mb = self.after_mb - self._before
        tag = f"[{self.label}] " if self.label else ""
        sign = "+" if self.delta_mb >= 0 else ""
        print(
            f"{tag}Memory: {self._before:.1f} MB → {self.after_mb:.1f} MB "
            f"({sign}{self.delta_mb:.1f} MB)"
        )


def dataframe_memory_mb(df: pd.DataFrame) -> float:
    return df.memory_usage(deep=True).sum() / 1024 ** 2


def report_dtypes_memory(df: pd.DataFrame, label: str = "") -> None:
    mb = dataframe_memory_mb(df)
    tag = f"  [{label}]" if label else ""
    print(f"{tag} DataFrame shape: {df.shape}  |  memory: {mb:.2f} MB")
    print(df.dtypes.to_string())
    print()


# ── dtype optimisation ───────────────────────────────────────────────────────

def optimise_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reduce DataFrame memory by choosing the smallest numeric type that
    preserves all values, and by using pandas nullable integers where possible.

    Strategy
    --------
    - square_id   : int32  (range 1-10000, fits int16 but int32 is safer)
    - timestamp   : int64  (Unix ms; keep full precision)
    - internet_activity : float32  (we lose ~7 decimal digits of precision,
                                    which is acceptable for a CDR proxy value)
    """
    before = dataframe_memory_mb(df)

    if "square_id" in df.columns:
        df["square_id"] = df["square_id"].astype(np.int32)
    if "time_interval_ms" in df.columns:
        df["time_interval_ms"] = df["time_interval_ms"].astype(np.int64)
    if "internet_activity" in df.columns:
        df["internet_activity"] = df["internet_activity"].astype(np.float32)

    after = dataframe_memory_mb(df)
    print(
        f"  dtype optimisation: {before:.2f} MB → {after:.2f} MB "
        f"({100*(before-after)/before:.1f}% reduction)"
    )
    return df


# ── Raw file loader ──────────────────────────────────────────────────────────

def _load_single_file(path: Path) -> pd.DataFrame:
    """
    Load one daily TSV file and aggregate internet_activity by
    (square_id, time_interval_ms), summing over country codes.
    Returns a DataFrame with columns: square_id, time_interval_ms, internet_activity.
    """
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        usecols=RAW_COLS,
        names=RAW_NAMES,
        dtype={"square_id": np.int32, "time_interval_ms": np.int64,
               "internet_activity": np.float32},
        na_values=["", " "],
    )
    # Aggregate over country codes
    df = (
        df.groupby(["square_id", "time_interval_ms"], sort=False)["internet_activity"]
        .sum()
        .reset_index()
    )
    df["internet_activity"] = df["internet_activity"].astype(np.float32)
    return df


def load_raw_data(
    raw_dir: Path = DATA_RAW,
    chunksize: int = 500_000,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load all daily TSV files from *raw_dir*, applying chunked I/O and dtype
    optimisation.  Files must match the pattern sms-call-internet-mi-*.txt.

    Memory strategy
    ---------------
    1. Read each file with explicit dtypes (avoids default object columns).
    2. Keep only the three relevant columns (usecols).
    3. Aggregate country-code rows immediately to reduce cardinality.
    4. Concatenate daily frames and re-aggregate to handle any cross-file
       duplicates.
    5. Cast to smallest safe types.

    Parameters
    ----------
    raw_dir   : directory containing raw .txt files
    chunksize : not used for whole-file reads but kept for API compatibility
    verbose   : print progress and memory stats

    Returns
    -------
    pd.DataFrame with columns square_id (int32), time_interval_ms (int64),
    internet_activity (float32), datetime (datetime64[ns]).
    """
    files = sorted(raw_dir.glob("sms-call-internet-mi-*.txt"))
    if not files:
        raise FileNotFoundError(
            f"No raw data files found in {raw_dir}.\n"
            "Download the dataset from Harvard Dataverse and place the "
            "sms-call-internet-mi-YYYY-MM-DD.txt files in data/raw/."
        )

    if verbose:
        print(f"Found {len(files)} raw files in {raw_dir}")

    with MemoryTracker("before loading"):
        pass

    daily_frames: list[pd.DataFrame] = []
    t0 = time.perf_counter()
    for i, fp in enumerate(files, 1):
        frame = _load_single_file(fp)
        daily_frames.append(frame)
        if verbose and i % 10 == 0:
            print(f"  Loaded {i}/{len(files)} files …")

    if verbose:
        print(f"  All files loaded in {time.perf_counter()-t0:.1f}s")

    with MemoryTracker("after concat (before optimise)"):
        df = pd.concat(daily_frames, ignore_index=True)
        del daily_frames
        gc.collect()

    before_mb = dataframe_memory_mb(df)
    if verbose:
        report_dtypes_memory(df, "before optimisation")

    # Final aggregation (guard against duplicate keys across files)
    df = (
        df.groupby(["square_id", "time_interval_ms"], sort=True)["internet_activity"]
        .sum()
        .reset_index()
    )
    df = optimise_dtypes(df)

    # Convert timestamp to datetime
    df["datetime"] = pd.to_datetime(df["time_interval_ms"], unit="ms")

    after_mb = dataframe_memory_mb(df)
    if verbose:
        report_dtypes_memory(df, "after optimisation")
        print(
            f"  Total memory reduction: {before_mb:.2f} MB → {after_mb:.2f} MB "
            f"({100*(before_mb-after_mb)/before_mb:.1f}%)"
        )

    return df


# ── Persistence (parquet) ────────────────────────────────────────────────────

def save_processed(df: pd.DataFrame, name: str = "milan_traffic") -> Path:
    """Save DataFrame to parquet for fast reloading."""
    path = DATA_PROCESSED / f"{name}.parquet"
    df.to_parquet(path, index=False, engine="pyarrow", compression="snappy")
    size_mb = path.stat().st_size / 1024 ** 2
    print(f"Saved {path}  ({size_mb:.1f} MB on disk)")
    return path


def load_processed(name: str = "milan_traffic") -> pd.DataFrame:
    """Load the pre-processed parquet file."""
    path = DATA_PROCESSED / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run load_raw_data() and save_processed() first."
        )
    df = pd.read_parquet(path, engine="pyarrow")
    print(f"Loaded {path}  shape={df.shape}")
    return df


# ── Area-level time series extraction ────────────────────────────────────────

def build_full_time_index() -> pd.DatetimeIndex:
    """Return the complete 10-minute DatetimeIndex for the two-month period."""
    return pd.date_range(
        start=DATASET_START,
        end=DATASET_END,
        freq=f"{INTERVAL_MINUTES}min",
    )


def get_area_series(
    df: pd.DataFrame,
    area_id: int,
    fill_method: str = "ffill",
) -> pd.Series:
    """
    Extract a complete time series for one geographic area.

    Missing time intervals (area had zero activity) are filled with 0 first,
    then forward-filled to handle any remaining NaNs caused by interpolation
    boundaries.  This is appropriate because 0 is a valid and common value
    for low-activity cells.

    Parameters
    ----------
    df          : full DataFrame from load_raw_data / load_processed
    area_id     : square_id to extract
    fill_method : 'ffill', 'zero', or 'interpolate'

    Returns
    -------
    pd.Series with DatetimeIndex, name=area_id, dtype float32
    """
    subset = df[df["square_id"] == area_id][["datetime", "internet_activity"]].copy()
    subset = subset.set_index("datetime")["internet_activity"]
    subset = subset.sort_index()

    # Reindex to complete time grid
    full_idx = build_full_time_index()
    subset = subset.reindex(full_idx)

    # Fill strategy: assume 0 for missing intervals (no CDRs = no traffic)
    subset = subset.fillna(0.0)

    if fill_method == "ffill":
        subset = subset.ffill()
    elif fill_method == "interpolate":
        subset = subset.interpolate(method="time")

    subset.name = area_id
    return subset.astype(np.float32)


def get_total_traffic_per_area(df: pd.DataFrame) -> pd.Series:
    """Return a Series of total two-month internet_activity indexed by square_id."""
    return (
        df.groupby("square_id")["internet_activity"]
        .sum()
        .sort_values(ascending=False)
    )


def find_highest_traffic_area(df: pd.DataFrame) -> int:
    """Return the square_id with the highest total internet traffic."""
    return int(get_total_traffic_per_area(df).idxmax())


def get_target_areas(df: pd.DataFrame) -> list[int]:
    """
    Return [highest_traffic_area, 4159, 4556] — the three areas used
    for forecasting (Task 3) and time-series analysis (Task 2).
    """
    top = find_highest_traffic_area(df)
    areas = [top] + [a for a in [4159, 4556] if a != top]
    return areas


# ── Dataset summary ──────────────────────────────────────────────────────────

def dataset_summary(df: pd.DataFrame) -> None:
    """Print a human-readable summary of the loaded dataset."""
    n_areas = df["square_id"].nunique()
    n_intervals = df["time_interval_ms"].nunique()
    t_min = df["datetime"].min()
    t_max = df["datetime"].max()
    total_traffic = df["internet_activity"].sum()
    missing_pct = df["internet_activity"].isna().mean() * 100

    print("=" * 55)
    print("Dataset Summary")
    print("=" * 55)
    print(f"  Areas (square_id):       {n_areas:,}")
    print(f"  Time intervals:          {n_intervals:,}")
    print(f"  Date range:              {t_min}  →  {t_max}")
    print(f"  Total internet activity: {total_traffic:,.0f}")
    print(f"  Missing values:          {missing_pct:.2f}%")
    print(f"  Memory usage:            {dataframe_memory_mb(df):.1f} MB")
    print("=" * 55)
