"""
forecasting_model.py

Financial Trend Forecasting Model
----------------------------------
A regularized regression time-series forecasting model that engineers lag,
rolling momentum, and calendar features to evaluate held-out accuracy and
project trends forward.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


FORECAST_HORIZON_WEEKS = 8
FORECAST_HORIZON_DAYS = FORECAST_HORIZON_WEEKS * 7

FEATURE_COLUMNS = [
    "lag_1",
    "lag_7",
    "rolling_7",
    "rolling_14",
    "dow_sin",
    "dow_cos",
    "is_weekend",
]


def load_real_data(csv_path: str, date_col: str = "date") -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=[date_col])
    if date_col != "date":
        df = df.rename(columns={date_col: "date"})
    return df.sort_values("date").reset_index(drop=True)


def engineer_features(df: pd.DataFrame, target_col: str = "demand") -> pd.DataFrame:
    df = df.copy()
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # Strictly shifted past values to avoid data leakage
    s = df[target_col]
    df["lag_1"] = s.shift(1)
    df["lag_7"] = s.shift(7)
    df["rolling_7"] = s.shift(1).rolling(window=7, min_periods=1).mean()
    df["rolling_14"] = s.shift(1).rolling(window=14, min_periods=1).mean()

    for col in ["lag_1", "lag_7", "rolling_7", "rolling_14"]:
        df[col] = df[col].bfill()

    return df


@dataclass
class ForecastResult:
    model: Ridge
    metrics: dict
    baseline_metrics: dict
    history: pd.DataFrame
    forecast: pd.DataFrame


def _compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def train_and_evaluate(
    df: pd.DataFrame,
    target_col: str = "demand",
    alpha: float = 10.0,
) -> tuple[Ridge, dict, dict, pd.DataFrame]:
    features = engineer_features(df, target_col)
    X = features[FEATURE_COLUMNS]
    y = features[target_col]

    # Chronological 80/20 split (never shuffle time series)
    split_idx = int(len(features) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    metrics = _compute_metrics(y_test, preds)

    # Naive persistence baseline (predict yesterday's value)
    naive_preds = X_test["lag_1"].to_numpy()
    baseline_metrics = _compute_metrics(y_test, naive_preds)

    return model, metrics, baseline_metrics, features


def forecast_forward(
    model: Ridge,
    history: pd.DataFrame,
    target_col: str = "demand",
    horizon_days: int = FORECAST_HORIZON_DAYS,
) -> pd.DataFrame:
    last_date = history["date"].max()
    series = list(history[target_col].astype(float).to_numpy())

    future_rows = []
    for i in range(1, horizon_days + 1):
        future_date = last_date + pd.Timedelta(days=i)
        day_of_week = future_date.dayofweek
        is_weekend = int(day_of_week >= 5)
        dow_sin = np.sin(2 * np.pi * day_of_week / 7)
        dow_cos = np.cos(2 * np.pi * day_of_week / 7)

        lag_1 = series[-1]
        lag_7 = series[-7] if len(series) >= 7 else series[0]
        rolling_7 = float(np.mean(series[-7:]))
        rolling_14 = float(np.mean(series[-14:]))

        row_features = pd.DataFrame([{
            "lag_1": lag_1,
            "lag_7": lag_7,
            "rolling_7": rolling_7,
            "rolling_14": rolling_14,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            "is_weekend": is_weekend,
        }])

        pred = float(model.predict(row_features[FEATURE_COLUMNS])[0])
        future_rows.append({"date": future_date, target_col: pred, "type": "forecast"})
        series.append(pred)

    return pd.DataFrame(future_rows)


def run_full_pipeline(
    df: pd.DataFrame,
    target_col: str = "demand",
    horizon_days: int = FORECAST_HORIZON_DAYS,
    alpha: float = 10.0,
) -> ForecastResult:
    model, metrics, baseline_metrics, features = train_and_evaluate(
        df, target_col=target_col, alpha=alpha
    )
    forecast = forecast_forward(model, features, target_col=target_col, horizon_days=horizon_days)
    history = features.copy()
    history["type"] = "history"
    return ForecastResult(
        model=model,
        metrics=metrics,
        baseline_metrics=baseline_metrics,
        history=history,
        forecast=forecast,
    )