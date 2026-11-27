"""
RetailPulse AI - corrected forecasting, evaluation and anomaly code.

Corrections made here (see the report, Chapter 4):
  1. Rolling_Mean_3 uses only the three PREVIOUS months (Sales.shift(1).rolling(3)).
  2. All models are compared on the same task: forecast 1, 2 and 3 months ahead from
     a moving cutoff (rolling origin), using only data available at the cutoff.
     A seasonal-naive baseline (same month last year) is included.
  3. The recursive forecast keeps the three most recent monthly values and appends
     each prediction exactly once.
  4. The weekly Z-score compares each week with the PRECEDING four completed weeks.
"""
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

XGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42)
FEATURES = ["Lag_1", "Lag_2", "Lag_3", "Rolling_Mean_3", "Month", "Quarter"]


# ---------------------------------------------------------------- data
def load_sales(path="data/train.csv"):
    df = pd.read_csv(path)
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True)
    return df


def monthly_series(df):
    """Monthly total sales indexed by month-end date."""
    daily = df.groupby("Order Date")["Sales"].sum()
    return daily.resample("ME").sum()


# ---------------------------------------------------------------- features
def make_feature_row(history, date):
    """Features for the month `date`, from the sales of the months BEFORE it.
    `history` is a list of monthly sales in date order (oldest first); only the last
    three values are used, so the target month can never leak into its own inputs."""
    l1, l2, l3 = history[-1], history[-2], history[-3]
    return {"Lag_1": l1, "Lag_2": l2, "Lag_3": l3,
            "Rolling_Mean_3": float(np.mean([l1, l2, l3])),
            "Month": date.month, "Quarter": date.quarter}


def build_training_frame(series):
    """Training table: one row per month that has three earlier months."""
    s = series.sort_index()
    frame = pd.DataFrame({"Sales": s})
    frame["Lag_1"] = s.shift(1)
    frame["Lag_2"] = s.shift(2)
    frame["Lag_3"] = s.shift(3)
    frame["Rolling_Mean_3"] = s.shift(1).rolling(3).mean()      # previous three months only
    frame["Month"] = frame.index.month
    frame["Quarter"] = frame.index.quarter
    return frame.dropna()


def recursive_forecast(model, series, steps=3, return_inputs=False):
    """Forecast `steps` months. Keeps the three most recent monthly values and appends
    each prediction once."""
    s = series.sort_index()
    history = list(s.values[-3:])                    # oldest -> newest
    dates = pd.date_range(s.index[-1] + pd.offsets.MonthEnd(), periods=steps, freq="ME")
    preds, inputs = [], []
    for d in dates:
        row = make_feature_row(history, d)
        inputs.append(row)
        pred = float(model.predict(pd.DataFrame([row])[FEATURES])[0])
        preds.append(pred)
        history.append(pred)                         # append once
        history = history[-3:]
    out = pd.Series(preds, index=dates)
    return (out, inputs) if return_inputs else out


def fit_xgb(series):
    from xgboost import XGBRegressor
    frame = build_training_frame(series)
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(frame[FEATURES], frame["Sales"])
    return model


# ---------------------------------------------------------------- models for evaluation
def forecast_xgb(series, steps=3):
    return recursive_forecast(fit_xgb(series), series, steps)


def forecast_sarima(series, steps=3):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    res = SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    return res.get_forecast(steps=steps).predicted_mean


def forecast_prophet(series, steps=3):
    import logging
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    logging.getLogger("prophet").setLevel(logging.ERROR)
    from prophet import Prophet
    train = pd.DataFrame({"ds": series.index, "y": series.values})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    m.fit(train)
    future = m.make_future_dataframe(periods=steps, freq="ME")
    return pd.Series(m.predict(future)["yhat"].tail(steps).values,
                     index=pd.date_range(series.index[-1] + pd.offsets.MonthEnd(), periods=steps, freq="ME"))


def forecast_seasonal_naive(series, steps=3):
    """Forecast = sales of the same month last year."""
    idx = pd.date_range(series.index[-1] + pd.offsets.MonthEnd(), periods=steps, freq="ME")
    vals = [series.loc[d - pd.DateOffset(years=1) + pd.offsets.MonthEnd(0)] for d in idx]
    return pd.Series(vals, index=idx)


MODELS = {"XGBoost": forecast_xgb, "Prophet": forecast_prophet,
          "SARIMA": forecast_sarima, "Seasonal naive": forecast_seasonal_naive}


# ---------------------------------------------------------------- rolling-origin evaluation
def rolling_origin(series, first_cutoff="2018-02-28", horizons=3, models=MODELS):
    """Train through each cutoff, forecast the next `horizons` months, move the cutoff on by one
    month, repeat. Only months that have an actual value are scored."""
    s = series.sort_index()
    cutoffs = [c for c in s.index if c >= pd.Timestamp(first_cutoff)
               and c + pd.offsets.MonthEnd(horizons) <= s.index[-1]]
    rows = []
    for c in cutoffs:
        train = s.loc[:c]
        for name, fn in models.items():
            pred = fn(train, horizons)
            for h, (d, p) in enumerate(pred.items(), start=1):
                rows.append(dict(Cutoff=c, Model=name, Horizon=h, Target=d,
                                 Actual=float(s.loc[d]), Predicted=float(p)))
    return pd.DataFrame(rows)


def score(frame):
    def m(g):
        e = g["Actual"] - g["Predicted"]
        return pd.Series({"MAE": e.abs().mean(), "RMSE": float(np.sqrt((e ** 2).mean())),
                          "MAPE": float((e.abs() / g["Actual"]).mean() * 100), "N": len(g)})
    by_h = frame.groupby(["Model", "Horizon"]).apply(m).reset_index()
    pooled = frame.groupby("Model").apply(m).reset_index()
    return pooled, by_h


# ---------------------------------------------------------------- weekly anomalies
def weekly_series(df):
    daily = df.groupby("Order Date")["Sales"].sum()
    return daily.resample("W").sum()


def trailing_zscore(weekly, window=4):
    """Z-score of each week against the PRECEDING `window` completed weeks.
    The first `window` weeks have no reference period and are not scored (NaN).
    If the reference weeks have zero spread, the week is not scored (NaN)."""
    ref_mean = weekly.shift(1).rolling(window).mean()
    ref_std = weekly.shift(1).rolling(window).std()
    ref_std = ref_std.where(ref_std > 0)
    return (weekly - ref_mean) / ref_std
