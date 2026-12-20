"""Demand / revenue forecasting with a Random Forest on lag features."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

LAGS = (1, 7, 14)


def _features(history: pd.Series, date: pd.Timestamp) -> list:
    """Build a feature row for `date` using only values before it."""
    lag_vals = [history.iloc[-l] for l in LAGS]
    roll7 = history.iloc[-7:].mean()
    return [date.dayofweek, date.month, date.day, int(date.dayofweek >= 5), *lag_vals, roll7]


def _make_xy(series: pd.Series):
    X, y = [], []
    for i in range(max(LAGS), len(series)):
        X.append(_features(series.iloc[:i], series.index[i]))
        y.append(series.iloc[i])
    return np.array(X), np.array(y)


def train_and_forecast(daily: pd.Series, horizon: int = 14, test_days: int = 30, seed: int = 42):
    """Returns (model_metrics, test_frame, forecast_series)."""
    daily = daily.asfreq("D").fillna(0)
    X, y = _make_xy(daily)
    idx = daily.index[max(LAGS):]

    X_tr, y_tr = X[:-test_days], y[:-test_days]
    X_te, y_te = X[-test_days:], y[-test_days:]

    model = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = {
        "MAE": round(mean_absolute_error(y_te, pred), 2),
        "MAPE_%": round(mean_absolute_percentage_error(y_te, pred) * 100, 2),
    }
    test_frame = pd.DataFrame({"actual": y_te, "predicted": pred}, index=idx[-test_days:])

    # refit on all data, then forecast recursively
    model.fit(X, y)
    history = daily.copy()
    preds = []
    for _ in range(horizon):
        next_date = history.index[-1] + pd.Timedelta(days=1)
        p = float(model.predict([_features(history, next_date)])[0])
        history.loc[next_date] = p
        preds.append((next_date, p))
    forecast = pd.Series(dict(preds), name="forecast_revenue")
    return metrics, test_frame, forecast
