# Comparative Time Series Analysis and Forecasting of Mobile Network Traffic

Analysis and forecasting of the Telecom Italia Milan (TIM) mobile network traffic dataset
using SARIMA, LSTM, and Transformer models.

---

## Project Structure

```
time-series-forecasting/
├── data/
│   ├── raw/              ← Place downloaded .txt files here
│   └── processed/        ← Auto-generated parquet cache
├── src/
│   ├── config.py         ← Central constants (paths, hyperparameters)
│   ├── data_loader.py    ← Task 1: efficient loading & memory management
│   ├── eda.py            ← Task 2: EDA functions and plots
│   ├── evaluation.py     ← Metrics (MAE, MAPE, RMSE) and timing
│   ├── visualization.py  ← Task 3 prediction and comparison plots
│   └── models/
│       ├── sarima_model.py      ← SARIMA(1,0,1)(1,1,1)[144]
│       ├── lstm_model.py        ← PyTorch LSTM
│       └── transformer_model.py ← PyTorch encoder-only Transformer
├── notebooks/
│   ├── 01_data_handling.py ← Task 1 notebook (Jupytext format)
│   ├── 02_eda.py           ← Task 2 notebook
│   └── 03_forecasting.py   ← Task 3 notebook
├── reports/figures/        ← All saved plots (auto-generated)
├── run_prediction.py       ← Standalone CLI prediction script
└── requirements.txt
```

---

## Dataset Download

1. Download the **Telecommunications activity dataset for Milan** from:
   https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/EGZHFV

2. Place all `sms-call-internet-mi-YYYY-MM-DD.txt` files in `data/raw/`.

3. Optionally download the **Grid dataset** (for spatial reference):
   https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/QJWLFU

---

## Installation

Works on Windows, Linux, and macOS.

```bash
# Create a virtual environment (recommended)
python -m venv .venv

# Activate:
#   Linux/macOS:
source .venv/bin/activate
#   Windows:
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Python version:** 3.10 or newer recommended.

---

## Running the Notebooks

The notebooks are written in [Jupytext](https://jupytext.readthedocs.io/) `.py` format
(VS Code renders these natively as interactive notebooks).

### Option A – VS Code (recommended)
Open any `notebooks/*.py` file. VS Code with the Jupyter extension renders
the `# %%` cell markers as an interactive notebook automatically.

### Option B – Convert to .ipynb and run in Jupyter
```bash
pip install jupytext
jupytext --to notebook notebooks/01_data_handling.py
jupytext --to notebook notebooks/02_eda.py
jupytext --to notebook notebooks/03_forecasting.py
jupyter notebook
```

### Option C – Run notebooks as plain Python scripts
```bash
cd notebooks
python 01_data_handling.py
python 02_eda.py
python 03_forecasting.py
```

**Run in order**: 01 → 02 → 03 (each notebook depends on outputs from the previous).

---

## Running the Standalone Prediction Script

```bash
# Run all three models on all three target areas
python run_prediction.py

# Run only LSTM and Transformer (skip slow SARIMA)
python run_prediction.py --skip-sarima

# Run on specific area IDs
python run_prediction.py --areas 5000 4159 4556

# Skip plot generation (faster, prints metrics only)
python run_prediction.py --no-plots
```

Output figures are saved to `reports/figures/`.

---

## Models

| Model | Type | Key hyperparameters |
|-------|------|---------------------|
| SARIMA(1,0,1)(1,1,1)[144] | Classical statistical | s=144 (daily), D=1 |
| LSTM | Neural network | lookback=1008, hidden=128, layers=2 |
| Transformer | Neural network | lookback=1008, d_model=64, nhead=4, layers=2 |

All models perform **one-step-ahead rolling forecasts** on the test week (Dec 16–22, 2013).

---

## Evaluation Metrics

- **MAE** – Mean Absolute Error: average |y − ŷ|
- **MAPE** – Mean Absolute Percentage Error: 100 × mean(|y − ŷ| / max(|y|, ε))
- **RMSE** – Root Mean Squared Error: √(mean(y − ŷ)²)

---

## Reproducing Results

1. Download dataset → `data/raw/`
2. Install dependencies
3. Run `python notebooks/01_data_handling.py` to build the parquet cache
4. Run `python run_prediction.py` to train all models and generate figures

All random seeds are fixed (`RANDOM_SEED = 42` in `src/config.py`).

---

## References

[1] G. Barlacchi et al., "A multi-source dataset of urban life in the city of Milan
    and the Province of Trentino," *Sci. Data*, 2, 150055 (2015).
    https://doi.org/10.1038/sdata.2015.55

[2] TIM Telecommunications activity – Milan (Harvard Dataverse):
    https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/EGZHFV

[3] TIM Grid – Milan (Harvard Dataverse):
    https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/QJWLFU
