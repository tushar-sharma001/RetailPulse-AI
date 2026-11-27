"""Re-creates every result file used by the dashboard with the corrected methods.
Run from the project folder:  python run_corrected_pipeline.py
"""
import json, os
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import IsolationForest
import retailpulse_pipeline as P

os.makedirs("outputs", exist_ok=True); os.makedirs("models", exist_ok=True)
df = P.load_sales(); monthly = P.monthly_series(df)

# ---- 1 + 2: leak-free features and one common rolling-origin evaluation ------------------
detail = P.rolling_origin(monthly, first_cutoff="2018-02-28", horizons=3)
pooled, by_h = P.score(detail)
pooled = pooled.sort_values("RMSE").reset_index(drop=True)
detail.to_csv("outputs/rolling_origin_forecasts.csv", index=False)
pooled[["Model", "MAE", "RMSE", "MAPE"]].round(2).to_csv("outputs/model_comparison.csv", index=False)
by_h.round(2).to_csv("outputs/model_comparison_by_horizon.csv", index=False)
best = pooled.iloc[0]["Model"]
print("Best model by pooled RMSE:", best)

# ---- 3: final three-month forecasts with the selected model -------------------------------
fn = P.MODELS[best]
final = fn(monthly, 3)
pd.DataFrame({"Forecast Month": final.index, "Predicted Sales": final.round(2).values}).to_csv("outputs/future_forecast.csv", index=False)

rows = []
segments = [("Category", c) for c in sorted(df["Category"].unique())] + [("Region", r) for r in sorted(df["Region"].unique())]
for col, name in segments:
    s = P.monthly_series(df[df[col] == name])
    f = fn(s, 3)
    rows += [dict(Date=d, Forecast=float(v), Segment=name) for d, v in f.items()]
pd.DataFrame(rows).to_csv("outputs/segment_forecasts.csv", index=False)

# the corrected XGBoost model is kept for reference (it ranked third)
xgb = P.fit_xgb(monthly)
joblib.dump(xgb, "models/xgboost_model.pkl")
xgb_fc, xgb_inputs = P.recursive_forecast(xgb, monthly, 3, return_inputs=True)
pd.DataFrame({"Forecast Month": xgb_fc.index, "Predicted Sales": xgb_fc.round(2).values}).to_csv("outputs/xgboost_forecast_reference.csv", index=False)
if best == "Prophet":
    from prophet import Prophet
    from prophet.serialize import model_to_json
    tr = pd.DataFrame({"ds": monthly.index, "y": monthly.values})
    pm = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False).fit(tr)
    open("models/prophet_model.json", "w").write(model_to_json(pm))

# ---- 4: weekly flags -----------------------------------------------------------------------
weekly = P.weekly_series(df)
iso = IsolationForest(contamination=0.08, random_state=42)
wk = weekly.reset_index(); wk.columns = ["Order Date", "Sales"]
wk["Anomaly"] = iso.fit_predict(wk[["Sales"]])
flags = wk[wk["Anomaly"] == -1]
flags.to_csv("outputs/weekly_anomalies.csv", index=False)
z = P.trailing_zscore(weekly)
zf = pd.DataFrame({"Order Date": weekly.index, "Sales": weekly.values, "Z_Score": z.values})
zf.to_csv("outputs/weekly_zscores.csv", index=False)
z_flag = z.abs() > 2
summary = pd.DataFrame([
    {"Method": "Isolation Forest (contamination 0.08)", "Weeks Flagged": int(len(flags)), "Weeks Scored": int(len(wk))},
    {"Method": "Trailing Z-Score (4 preceding weeks, |z| > 2)", "Weeks Flagged": int(z_flag.sum()), "Weeks Scored": int(z.notna().sum())},
])
summary.to_csv("outputs/anomaly_method_comparison.csv", index=False)
both = set(flags["Order Date"]) & set(weekly.index[z_flag.values])
print(summary.to_string(index=False)); print("flagged by both methods:", len(both))
for w in (4, 8, 12):
    zz = P.trailing_zscore(weekly, w); print("window", w, "flagged", int((zz.abs() > 2).sum()), "of", int(zz.notna().sum()))

# ---- 6: relabel the revenue-based segments ---------------------------------------------------
cl = pd.read_csv("outputs/product_clusters.csv")
cl["Demand_Segment"] = cl["Demand_Segment"].replace({"Low Demand Products": "Lower-Revenue Subcategories"})
cl.to_csv("outputs/product_clusters.csv", index=False)
print(cl["Demand_Segment"].value_counts().to_dict())
json.dump({"best_model": best, "xgb_inputs": [{k: float(v) for k, v in r.items()} for r in xgb_inputs]}, open("outputs/_run_summary.json", "w"), indent=1, default=float)
