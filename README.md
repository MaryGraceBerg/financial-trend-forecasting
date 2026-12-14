# Financial Trend Forecasting Model

A regularized regression time-series forecasting pipeline that analyzes historical CSV datasets (synthetic demand data or real market/ETF exports) to capture weekly seasonality and short-term momentum, evaluate held-out accuracy, and project 8-week (56-day) forward trends.

## How it works

1. **`data_generator.py`** – produces a synthetic 365-day daily demand dataset with trend, weekly seasonality, and promotional spikes for quick end-to-end testing when no external CSV is passed.
   > **Note:** The pipeline is built to run on any CSV with a date column and a numeric target column (including real ETF/fund exports such as `data/ETF_data_log.csv`).
2. **`forecasting_model.py`** – the core feature-engineering, training, and forecasting module:
   - Engineers time-aware, leak-free features: lagged values (`lag_1`, `lag_7`), shifted 7- and 14-day rolling averages (`rolling_7`, `rolling_14`), cyclical day-of-week encodings (`dow_sin`, `dow_cos`), and weekend indicators (`is_weekend`).
   - Trains a regularized **`Ridge` regression** model (`alpha=10.0`) on an 80/20 chronological train/test split (no shuffling, preventing future data leakage).
   - Evaluates out-of-sample performance with **MAE**, **RMSE**, and **$R^2$**, alongside a naive `lag_1` persistence baseline.
   - Recursively projects 56 days (8 weeks) forward, feeding each prediction into subsequent lag and rolling features.
3. **`main.py`** – CLI entry point that validates input columns, runs the end-to-end pipeline, prints test metrics and forecast rows, and exports `forecast.csv` and `forecast_plot.png`.

## Example Run & Model Iteration

When applied to log-transformed ETF trading volume (`data/ETF_data_log.csv`, target `log_volume`):
- **Initial baseline (`LinearRegression` with linear time index):** Produced negative out-of-sample $R^2$ (`-0.42`) and a repetitive forecast wave due to unregularized trend extrapolation and correlated rolling features on spiky volume data.
- **Updated model (`Ridge` regression with lag + rolling + calendar features):** Improved held-out chronological test performance to **MAE: 0.31**, **RMSE: 0.44**, and **$R^2$: 0.10**.

```bash
python main.py --data data/ETF_data_log.csv --date-col Date --target-col log_volume --output-dir output_ftec_log
