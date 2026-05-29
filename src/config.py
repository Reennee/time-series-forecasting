"""Central configuration for all project constants."""

from pathlib import Path
import pandas as pd

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

for _p in (DATA_PROCESSED, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# ── Dataset schema ───────────────────────────────────────────────────────────
# sms-call-internet-mi-YYYY-MM-DD.txt columns (0-indexed):
# 0: square_id, 1: time_interval_ms, 2: country_code,
# 3: sms_in, 4: sms_out, 5: call_in, 6: call_out, 7: internet_activity
RAW_COLS = [0, 1, 7]          # only square_id, time_interval, internet_activity
RAW_NAMES = ["square_id", "time_interval_ms", "internet_activity"]

# ── Time parameters ──────────────────────────────────────────────────────────
INTERVAL_MINUTES = 10
INTERVALS_PER_DAY = 144       # 6 per hour × 24 hours
INTERVALS_PER_WEEK = 1008     # 144 × 7

DATASET_START = pd.Timestamp("2013-11-01")
DATASET_END   = pd.Timestamp("2013-12-31 23:59:59")
TEST_START    = pd.Timestamp("2013-12-16")
TEST_END      = pd.Timestamp("2013-12-22 23:59:59")

# ── Target areas ─────────────────────────────────────────────────────────────
FIXED_AREA_IDS = [4159, 4556]   # always included; highest-traffic area added at runtime

# ── Forecasting ───────────────────────────────────────────────────────────────
LOOKBACK = INTERVALS_PER_WEEK   # 1 week of 10-min history = 1008 steps

# ── SARIMA ───────────────────────────────────────────────────────────────────
SARIMA_ORDER          = (1, 0, 1)
SARIMA_SEASONAL_ORDER = (1, 1, 1, INTERVALS_PER_DAY)  # daily seasonality s=144

# ── LSTM ─────────────────────────────────────────────────────────────────────
LSTM_HIDDEN   = 128
LSTM_LAYERS   = 2
LSTM_DROPOUT  = 0.2
LSTM_LR       = 1e-3
LSTM_EPOCHS   = 50
LSTM_BATCH    = 64
LSTM_PATIENCE = 10   # more patience → fewer premature stops

# ── Transformer ──────────────────────────────────────────────────────────────
TF_D_MODEL    = 128  # wider → more capacity for complex temporal patterns
TF_NHEAD      = 4
TF_LAYERS     = 2
TF_DROPOUT    = 0.1
TF_LR         = 5e-4  # slightly lower LR → smoother convergence
TF_EPOCHS     = 50
TF_BATCH      = 64
TF_PATIENCE   = 10

# ── Reproducibility ───────────────────────────────────────────────────────────
RANDOM_SEED = 42
