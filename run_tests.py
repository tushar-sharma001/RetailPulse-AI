"""
Automated tests for RetailPulse AI (run from the project folder:  python run_tests.py).

Every test states what it checks and compares the real result with the expected result.
Results are printed and saved to test_results.json.
"""
import json, os, sys, time, hashlib, warnings, logging, collections
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
APP = os.path.join(HERE, "app.py")

import retailpulse_pipeline as P
from streamlit.testing.v1 import AppTest

RESULTS, REGISTRY = [], []


def test(tid, level, case, expected):
    def wrap(fn):
        REGISTRY.append((tid, level, case, expected, fn))
        return fn
    return wrap


def run_page(page=None):
    at = AppTest.from_file(APP, default_timeout=180).run()
    if page and page != "Home":
        at.sidebar.radio[0].set_value(page).run()
    return at


def money(x):
    return f"${x:,.2f}"


# ------------------------------------------------------------------ data used by many tests
DF = P.load_sales()
MONTHLY = P.monthly_series(DF)
WEEKLY = P.weekly_series(DF)
TOTAL = DF["Sales"].sum()

# ================================================================== UNIT
@test("U1", "Unit", "Day-first conversion of Order Date", "No invalid dates; range 2015-01-03 to 2018-12-30")
def _():
    d = DF["Order Date"]
    return (d.isna().sum() == 0 and str(d.min().date()) == "2015-01-03" and str(d.max().date()) == "2018-12-30",
            f"invalid={int(d.isna().sum())}; {d.min().date()} to {d.max().date()}")

@test("U2", "Unit", "Shipping days calculation", "Every value between 0 and 7; mean 3.96")
def _():
    sd = (DF["Ship Date"] - DF["Order Date"]).dt.days
    return (sd.min() >= 0 and sd.max() <= 7 and abs(sd.mean() - 3.96) < 0.01), f"min={sd.min()}, max={sd.max()}, mean={sd.mean():.2f}"

@test("U3", "Unit", "Error metrics on known values (actual 100, 200, 300; predicted 110, 190, 330)", "MAE 16.67, RMSE 19.15, MAPE 8.33%")
def _():
    fr = pd.DataFrame({"Model": "x", "Horizon": 1, "Actual": [100, 200, 300.0], "Predicted": [110, 190, 330.0]})
    pooled, _ = P.score(fr)
    r = pooled.iloc[0]
    return (abs(r.MAE - 16.67) < .01 and abs(r.RMSE - 19.15) < .01 and abs(r.MAPE - 8.33) < .01), f"MAE {r.MAE:.2f}, RMSE {r.RMSE:.2f}, MAPE {r.MAPE:.2f}%"

def _app_funcs():
    import ast
    tree = ast.parse(open(APP).read()); ns = {"pd": pd, "np": np}
    for node in tree.body:
        if (isinstance(node, ast.FunctionDef) and node.name in ("validate_comparison_df", "get_best_model_row")) or \
           (isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "REQUIRED_COMPARISON_COLUMNS" for t in node.targets)):
            exec(compile(ast.Module([node], []), APP, "exec"), ns)
    return ns
NS = _app_funcs()
GOOD = pd.read_csv("outputs/model_comparison.csv")
WRONG = pd.read_csv("outputs/anomaly_method_comparison.csv")      # a table with the wrong columns

@test("U4", "Unit", "validate_comparison_df with the correct table", "True")
def _():
    v = NS["validate_comparison_df"](GOOD); return v is True, v

@test("U5", "Unit", "validate_comparison_df with a table that has the wrong columns", "False and no crash")
def _():
    v = NS["validate_comparison_df"](WRONG); return v is False, v

KNOWN = pd.DataFrame({"Model": ["A", "B", "C"], "MAE": [1.0, 2.0, 3.0], "RMSE": [5.0, 3.0, 9.0], "MAPE": [1.0, 1.0, 1.0]})   # known minimum RMSE: B

@test("U6", "Unit", "get_best_model_row on a table with a known minimum (RMSE 5, 3, 9)", "Returns model B (RMSE 3)")
def _():
    r = NS["get_best_model_row"](KNOWN); return r["Model"] == "B" and r["RMSE"] == 3.0, f"{r['Model']} (RMSE {r['RMSE']})"

@test("U7", "Unit", "get_best_model_row with the wrong table", "None")
def _():
    r = NS["get_best_model_row"](WRONG); return r is None, r

@test("U8", "Unit", "Rolling mean uses only earlier months: change June 2018 sales, compare June inputs", "All June 2018 inputs unchanged; July 2018 inputs change")
def _():
    base = P.build_training_frame(MONTHLY)
    alt = MONTHLY.copy(); alt.loc[pd.Timestamp("2018-06-30")] *= 3
    alt = P.build_training_frame(alt)
    june, july = pd.Timestamp("2018-06-30"), pd.Timestamp("2018-07-31")
    same = base.loc[june, P.FEATURES].equals(alt.loc[june, P.FEATURES])
    diff = not base.loc[july, P.FEATURES].equals(alt.loc[july, P.FEATURES])
    return same and diff, f"June inputs unchanged={same}; July inputs changed={diff}"

@test("U9", "Unit", "Rolling_Mean_3 for June 2018 equals the mean of March, April and May 2018", "Equal")
def _():
    fr = P.build_training_frame(MONTHLY)
    exp = MONTHLY.loc["2018-03-31":"2018-05-31"].mean()
    got = fr.loc[pd.Timestamp("2018-06-30"), "Rolling_Mean_3"]
    return abs(exp - got) < 1e-6, f"{got:,.2f} vs {exp:,.2f}"

@test("U10", "Unit", "Trailing Z-score on hand examples", "First 4 weeks not scored; zero spread not scored; [10,12,8,10,40] gives z = 18.37")
def _():
    z1 = P.trailing_zscore(pd.Series([10, 12, 8, 10, 40.0]))
    z2 = P.trailing_zscore(pd.Series([10, 10, 10, 10, 100.0]))
    ok = z1.iloc[:4].isna().all() and abs(z1.iloc[4] - 18.3712) < 0.01 and np.isnan(z2.iloc[4])
    return ok, f"first four NaN={z1.iloc[:4].isna().all()}; z={z1.iloc[4]:.2f}; zero-spread week={z2.iloc[4]}"

@test("U11", "Unit", "Largest possible |z| for a centred 4-week window that includes the week itself", "Never above 1.5, so |z| > 2 cannot fire")
def _():
    rng = np.random.default_rng(1); worst = 0
    for _ in range(300):
        s = pd.Series(rng.lognormal(8, 1.5, 60))
        z = (s - s.rolling(4, center=True).mean()) / s.rolling(4, center=True).std()
        worst = max(worst, z.abs().max())
    return worst <= 1.5 + 1e-9, f"largest |z| in 300 random series = {worst:.4f}"

# ================================================================== MODULE
@test("M1", "Module", "Data preparation: size, duplicates, missing values", "9,800 rows, 18 columns, 0 duplicates, 11 missing postal codes")
def _():
    raw = pd.read_csv("data/train.csv")
    return (raw.shape == (9800, 18) and raw.duplicated().sum() == 0 and raw["Postal Code"].isna().sum() == 11), \
        f"{raw.shape[0]} rows, {raw.shape[1]} columns, {int(raw.duplicated().sum())} duplicates, {int(raw['Postal Code'].isna().sum())} missing"

@test("M2", "Module", "Aggregation to monthly and weekly series", "48 monthly points and 209 weekly points")
def _():
    return len(MONTHLY) == 48 and len(WEEKLY) == 209, f"{len(MONTHLY)} monthly, {len(WEEKLY)} weekly"

@test("M3", "Module", "Recursive forecast: lag inputs for January, February and March (stub model predicting 1000, 2000, 3000)",
      "Jan: Dec, Nov, Oct. Feb: predicted Jan, Dec, Nov. Mar: predicted Feb, predicted Jan, Dec")
def _():
    class Stub:
        def __init__(self): self.k = 0
        def predict(self, X): self.k += 1; return [1000.0 * self.k]
    _, inp = P.recursive_forecast(Stub(), MONTHLY, 3, return_inputs=True)
    dec, nov, octo = MONTHLY.iloc[-1], MONTHLY.iloc[-2], MONTHLY.iloc[-3]
    exp = [(dec, nov, octo), (1000.0, dec, nov), (2000.0, 1000.0, dec)]
    got = [(r["Lag_1"], r["Lag_2"], r["Lag_3"]) for r in inp]
    means_ok = all(abs(r["Rolling_Mean_3"] - np.mean([r["Lag_1"], r["Lag_2"], r["Lag_3"]])) < 1e-9 for r in inp)
    ok = all(np.allclose(g, e) for g, e in zip(got, exp)) and means_ok
    return ok, f"Feb inputs = ({got[1][0]:,.0f}, {got[1][1]:,.0f}, {got[1][2]:,.0f}); Mar inputs = ({got[2][0]:,.0f}, {got[2][1]:,.0f}, {got[2][2]:,.0f})"

@test("M4", "Module", "Overall forecast file", "3 rows: 31 Jan, 28 Feb and 31 Mar 2019; finite and positive")
def _():
    f = pd.read_csv("outputs/future_forecast.csv", parse_dates=["Forecast Month"])
    dates = [d.strftime("%Y-%m-%d") for d in f["Forecast Month"]]
    ok = dates == ["2019-01-31", "2019-02-28", "2019-03-31"] and np.isfinite(f["Predicted Sales"]).all() and (f["Predicted Sales"] > 0).all()
    return ok, f"{len(f)} rows; {dates}; total {f['Predicted Sales'].sum():,.2f}"

@test("M5", "Module", "Segment forecast file", "7 segments (3 categories, 4 regions) x 3 months = 21 rows")
def _():
    s = pd.read_csv("outputs/segment_forecasts.csv", parse_dates=["Date"])
    ok = len(s) == 21 and s["Segment"].nunique() == 7 and set(s["Segment"]) == set(DF["Category"]) | set(DF["Region"])
    return ok, f"{len(s)} rows; segments {sorted(s['Segment'].unique())}"

@test("M6", "Module", "Isolation Forest output", "17 weeks flagged (label -1) out of 209")
def _():
    a = pd.read_csv("outputs/weekly_anomalies.csv")
    return len(a) == 17 and set(a["Anomaly"]) == {-1}, f"{len(a)} rows; labels {sorted(a['Anomaly'].unique())}"

@test("M7", "Module", "Trailing Z-score output", "205 of 209 weeks scored (first four not scored); 40 flagged with |z| > 2")
def _():
    z = pd.read_csv("outputs/weekly_zscores.csv")
    scored, flagged = int(z["Z_Score"].notna().sum()), int((z["Z_Score"].abs() > 2).sum())
    return scored == 205 and flagged == 40 and z["Z_Score"].iloc[:4].isna().all(), f"scored={scored}, flagged={flagged}"

@test("M8", "Module", "Segmentation output", "17 sub-categories; segment sizes 6, 5, 4, 2; no segment named Low Demand Products")
def _():
    c = pd.read_csv("outputs/product_clusters.csv")
    sizes = sorted(c["Demand_Segment"].value_counts().tolist())
    ok = len(c) == 17 and sizes == [2, 4, 5, 6] and "Low Demand Products" not in set(c["Demand_Segment"]) and "Lower-Revenue Subcategories" in set(c["Demand_Segment"])
    return ok, f"{len(c)} rows; sizes {sizes}; segments {sorted(c['Demand_Segment'].unique())}"

@test("M9", "Module", "Model comparison files", "4 models incl. Seasonal naive; ranked by RMSE; by-horizon file has 12 rows with 8 forecasts each")
def _():
    g = pd.read_csv("outputs/model_comparison.csv"); h = pd.read_csv("outputs/model_comparison_by_horizon.csv")
    ok = set(g["Model"]) == {"Prophet", "SARIMA", "XGBoost", "Seasonal naive"} and len(h) == 12 and (h["N"] == 8).all()
    return ok, f"models {g.sort_values('RMSE')['Model'].tolist()}; by-horizon rows {len(h)}, forecasts per row={sorted(int(n) for n in h['N'].unique())}"

@test("M10", "Module", "Rolling-origin evaluation design", "8 cutoffs (Feb to Sep 2018), targets Mar to Dec 2018, 3 horizons, 96 forecasts")
def _():
    d = pd.read_csv("outputs/rolling_origin_forecasts.csv", parse_dates=["Cutoff", "Target"])
    ok = d["Cutoff"].nunique() == 8 and d["Target"].min() == pd.Timestamp("2018-03-31") and d["Target"].max() == pd.Timestamp("2018-12-31") \
        and len(d) == 96 and (d["Target"] > d["Cutoff"]).all()
    return ok, f"{d['Cutoff'].nunique()} cutoffs, targets {d['Target'].min().date()} to {d['Target'].max().date()}, {len(d)} forecasts"

# ================================================================== INTEGRATION
@test("I1", "Integration", "Region totals add up to overall sales", "Equal")
def _():
    t = DF.groupby("Region")["Sales"].sum().sum(); return abs(t - TOTAL) < .01, f"{t:,.2f} vs {TOTAL:,.2f}"

@test("I2", "Integration", "Category totals add up to overall sales", "Equal")
def _():
    t = DF.groupby("Category")["Sales"].sum().sum(); return abs(t - TOTAL) < .01, f"{t:,.2f} vs {TOTAL:,.2f}"

@test("I3", "Integration", "Monthly series total equals overall sales", "Equal")
def _():
    return abs(MONTHLY.sum() - TOTAL) < .01, f"{MONTHLY.sum():,.2f} vs {TOTAL:,.2f}"

@test("I4", "Integration", "Weekly series total equals overall sales", "Equal")
def _():
    return abs(WEEKLY.sum() - TOTAL) < .01, f"{WEEKLY.sum():,.2f} vs {TOTAL:,.2f}"

@test("I5", "Integration", "Flagged weeks exist in the 209-week series", "All 17 dates present")
def _():
    a = pd.read_csv("outputs/weekly_anomalies.csv", parse_dates=["Order Date"])
    n = int(a["Order Date"].isin(WEEKLY.index).sum()); return n == 17, f"{n} of 17"

@test("I6", "Integration", "Cluster file sub-categories match the dataset", "Same 17 names")
def _():
    c = pd.read_csv("outputs/product_clusters.csv"); return set(c["Sub-Category"]) == set(DF["Sub-Category"]), f"match={set(c['Sub-Category']) == set(DF['Sub-Category'])}"

@test("I7", "Integration", "Saved scaler and K-Means reproduce the exported label of every sub-category (original feature order)",
      "17 of 17 predicted labels equal the exported labels, matched by sub-category")
def _():
    import joblib
    sc, km = joblib.load("models/scaler.pkl"), joblib.load("models/kmeans.pkl")
    c = pd.read_csv("outputs/product_clusters.csv")
    order = ["Total_Sales", "Growth_Rate", "Sales_Volatility", "Avg_Order_Value"]
    names_ok = list(getattr(sc, "feature_names_in_", order)) == order
    pred = pd.Series(km.predict(sc.transform(c[order])), index=c["Sub-Category"])
    exported = pd.Series(c["Cluster"].values, index=c["Sub-Category"])
    n = int((pred == exported).sum())
    return names_ok and n == 17 and len(pred) == 17, f"feature order ok={names_ok}; {n} of {len(pred)} labels match"

@test("I8", "Integration", "Saved evaluation can be reproduced: seasonal naive for all rows and XGBoost for the September 2018 cutoff",
      "All recomputed forecasts equal the saved ones")
def _():
    d = pd.read_csv("outputs/rolling_origin_forecasts.csv", parse_dates=["Cutoff", "Target"])
    sn = d[d["Model"] == "Seasonal naive"]; bad = 0
    for c, g in sn.groupby("Cutoff"):
        f = P.forecast_seasonal_naive(MONTHLY.loc[:c], 3)
        bad += int((~np.isclose(f.values, g.sort_values("Horizon")["Predicted"].values)).sum())
    c = pd.Timestamp("2018-09-30"); f = P.forecast_xgb(MONTHLY.loc[:c], 3)
    g = d[(d["Model"] == "XGBoost") & (d["Cutoff"] == c)].sort_values("Horizon")["Predicted"].values
    bad_x = int((~np.isclose(f.values, g, rtol=1e-3)).sum())
    return bad == 0 and bad_x == 0, f"seasonal naive mismatches={bad}; XGBoost mismatches={bad_x}"

@test("I9", "Integration", "future_forecast.csv equals the forecast of the selected model recomputed from the data", "Equal within 0.05")
def _():
    best = pd.read_csv("outputs/model_comparison.csv").sort_values("RMSE").iloc[0]["Model"]
    f = P.MODELS[best](MONTHLY, 3); saved = pd.read_csv("outputs/future_forecast.csv")["Predicted Sales"].values
    return np.allclose(f.values, saved, atol=0.05), f"model={best}; recomputed {np.round(f.values, 2).tolist()} vs saved {saved.tolist()}"

# ================================================================== SYSTEM
for i, page in enumerate(["Home", "Executive Dashboard", "Forecast Explorer", "Anomaly Detection", "Demand Segmentation", "Model Performance"], 1):
    def make(page):
        def fn():
            t = time.time(); at = run_page(page)
            return len(at.exception) == 0, f"exceptions={len(at.exception)}, metrics={len(at.metric)}, {time.time() - t:.1f}s"
        return fn
    test(f"S{i}", "System", f"Open page: {page}", "Page renders without exception")(make(page))

# ================================================================== WHITE BOX
@test("W1", "White box", "get_best_model_row: valid columns, non-empty table with a known minimum", "Returns the lowest-RMSE row (model B)")
def _():
    r = NS["get_best_model_row"](KNOWN); return r["Model"] == "B", r["Model"]

@test("W2", "White box", "get_best_model_row: missing columns", "Returns None")
def _():
    r = NS["get_best_model_row"](WRONG); return r is None, r

@test("W3", "White box", "get_best_model_row: required columns but empty table", "Returns None")
def _():
    r = NS["get_best_model_row"](pd.DataFrame(columns=["Model", "MAE", "RMSE", "MAPE"])); return r is None, r

@test("W4", "White box", "trailing_zscore: weeks whose reference weeks have zero spread", "Not scored (NaN); no division error")
def _():
    z = P.trailing_zscore(pd.Series([5.0, 5, 5, 5, 9, 5, 5, 5, 5, 20]))
    return bool(np.isnan(z.iloc[4]) and np.isnan(z.iloc[9])), f"z[4]={z.iloc[4]}, z[9]={z.iloc[9]}"

# ================================================================== BLACK BOX
def kpis(at): return {m.label: m.value for m in at.metric}

@test("B1", "Black box", "Executive Dashboard KPIs with no filter", "Total Sales $2,261,537; Orders 4,922; Customers 793; Products 1,861; Average Order Value $459.48")
def _():
    k = kpis(run_page("Executive Dashboard")); exp_aov = f"${TOTAL / DF['Order ID'].nunique():.2f}"
    ok = k.get("Total Sales") == "$2,261,537" and k.get("Orders") == "4,922" and k.get("Customers") == "793" and k.get("Products") == "1,861" and k.get("Average Order Value") == exp_aov == "$459.48"
    return ok, "; ".join(f"{a}={b}" for a, b in list(k.items())[:6])

@test("B2", "Black box", "Filter Region = West", "Total Sales $710,220; Average Order Value = West sales / West distinct orders")
def _():
    at = run_page("Executive Dashboard"); [s for s in at.selectbox if s.label == "Region"][0].set_value("West").run()
    k = kpis(at); w = DF[DF["Region"] == "West"]; aov = f"${w['Sales'].sum() / w['Order ID'].nunique():.2f}"
    return k["Total Sales"] == f"${w['Sales'].sum():,.0f}" == "$710,220" and k["Average Order Value"] == aov, f"Total Sales={k['Total Sales']}, AOV={k['Average Order Value']} (expected {aov})"

@test("B3", "Black box", "Filter Region = West and Category = Technology", "Sales, orders and average order value equal the same subset calculated from the data")
def _():
    at = run_page("Executive Dashboard")
    [s for s in at.selectbox if s.label == "Region"][0].set_value("West").run()
    [s for s in at.selectbox if s.label == "Category"][0].set_value("Technology").run()
    k = kpis(at); w = DF[(DF["Region"] == "West") & (DF["Category"] == "Technology")]
    exp = (f"${w['Sales'].sum():,.0f}", f"{w['Order ID'].nunique():,}", f"${w['Sales'].sum() / w['Order ID'].nunique():.2f}")
    got = (k["Total Sales"], k["Orders"], k["Average Order Value"])
    return got == exp, f"displayed {got}; expected {exp}"

def shown_forecast(at): return at.dataframe[0].value.reset_index(drop=True)

@test("B4", "Black box", "Forecast Explorer, Overall Sales, horizon 1, 2 and 3", "Displayed row count, dates and values equal the first h rows of future_forecast.csv")
def _():
    f = pd.read_csv("outputs/future_forecast.csv", parse_dates=["Forecast Month"]); at = run_page("Forecast Explorer"); notes = []; ok = True
    for h in (1, 2, 3):
        at.slider[0].set_value(h).run(); d = shown_forecast(at); e = f.head(h)
        good = len(d) == h and list(pd.to_datetime(d["Date"])) == list(e["Forecast Month"]) and np.allclose(d["Forecast"].values, e["Predicted Sales"].values)
        ok &= good; notes.append(f"h={h}: rows={len(d)}, dates and values match={good}")
    return ok, "; ".join(notes)

@test("B5", "Black box", "Forecast Explorer, each of the 7 categories and regions, horizons 1, 2 and 3 (21 selections)", "Displayed rows, dates and values equal the rows of segment_forecasts.csv for that segment")
def _():
    s = pd.read_csv("outputs/segment_forecasts.csv", parse_dates=["Date"]); at = run_page("Forecast Explorer"); ok = True; n = 0; bad = []
    for level, names in (("Category", sorted(DF["Category"].unique())), ("Region", sorted(DF["Region"].unique()))):
        at.selectbox[0].set_value(level).run()
        for name in names:
            at.selectbox[1].set_value(name).run()
            for h in (1, 2, 3):
                at.slider[0].set_value(h).run(); d = shown_forecast(at); e = s[s["Segment"] == name].head(h).reset_index(drop=True)
                good = len(d) == h and list(pd.to_datetime(d["Date"])) == list(e["Date"]) and np.allclose(d["Forecast"].values, e["Forecast"].values)
                n += 1
                if not good: bad.append(f"{name} h={h} rows={len(d)}"); ok = False
    return ok, f"{n} selections checked; mismatches: {bad if bad else 'none'}"

@test("B10", "Black box", "Forecast Explorer, Region = South, horizon 2 months", "Exactly two rows, 31 Jan and 28 Feb 2019, with the dates and amounts of segment_forecasts.csv")
def _():
    s = pd.read_csv("outputs/segment_forecasts.csv", parse_dates=["Date"]); e = s[s["Segment"] == "South"].head(2).reset_index(drop=True)
    at = run_page("Forecast Explorer"); at.selectbox[0].set_value("Region").run(); at.selectbox[1].set_value("South").run(); at.slider[0].set_value(2).run()
    d = shown_forecast(at); dates = [x.strftime("%Y-%m-%d") for x in pd.to_datetime(d["Date"])]
    ok = len(d) == 2 and dates == ["2019-01-31", "2019-02-28"] and np.allclose(d["Forecast"].values, e["Forecast"].values, rtol=0, atol=1e-6)
    return ok, f"{len(d)} rows; {dates}; amounts {[f'${v:,.2f}' for v in d['Forecast']]}"

@test("B6", "Black box", "Sidebar dataset summary", "Shows the full labels '9,800 Order Lines' and '2015\u20132018'; shows neither 9,994 nor 2014")
def _():
    side = " ".join(str(m.value) for m in run_page("Home").sidebar.markdown)
    ok = "9,800 Order Lines" in side and "2015\u20132018" in side and "9,994" not in side and "2014" not in side
    return ok, ("shows 9,800 Order Lines and 2015\u20132018" if ok else "still shows the old text: " + side.replace("\n", " ")[:80])

@test("B7", "Black box", "Segmentation page card label and value", "Card named 'Mean of 17 Subcategory Averages' shows $430.17 (each average is sales per order line); the all-lines average is $230.77")
def _():
    k = kpis(run_page("Demand Segmentation")); c = pd.read_csv("outputs/product_clusters.csv")
    exp = f"${c['Avg_Order_Value'].mean():.2f}"; all_lines = f"${TOTAL / len(DF):.2f}"
    ok = k.get("Mean of 17 Subcategory Averages") == exp == "$430.17" and "Avg Sales per Order Line" not in k and all_lines == "$230.77"
    return ok, "; ".join(f"{a}={b}" for a, b in k.items()) + f"; all-lines average = {all_lines}"

@test("B8", "Black box", "Segmentation page wording", "Shows 'Lower-Revenue Subcategories' and 'Proposed Stocking Approaches'; no 'Low Demand'")
def _():
    at = run_page("Demand Segmentation")
    text = " ".join([str(m.value) for m in at.markdown] + [str(s.value) for s in at.subheader] + [str(c.value) for c in at.caption])
    shown = " ".join(str(df.value.to_string()) for df in at.dataframe)
    ok = "Lower-Revenue Subcategories" in text and "Proposed Stocking Approaches" in text and "Low Demand" not in text and "Low Demand" not in shown
    return ok, f"proposals heading={'Proposed Stocking Approaches' in text}; old label present={'Low Demand' in text or 'Low Demand' in shown}"

@test("B9", "Black box", "Model Performance page shows the selected model and its metrics from the file", "Selected model and MAE, RMSE and MAPE equal the best row of model_comparison.csv")
def _():
    k = kpis(run_page("Model Performance")); best = GOOD.loc[GOOD["RMSE"].idxmin()]
    ok = k.get("Selected Model") == best["Model"] and k.get("MAE") == f"{best['MAE']:.2f}" and k.get("RMSE") == f"{best['RMSE']:.2f}" and k.get("MAPE") == f"{best['MAPE']:.2f}%"
    return ok, "; ".join(f"{a}={b}" for a, b in k.items())

# ================================================================== run
def main():
    for tid, level, case, expected, fn in REGISTRY:
        try:
            ok, actual = fn(); status = "Pass" if ok else "Fail"
        except Exception as e:
            status, actual = "Fail", f"error: {type(e).__name__}: {str(e)[:120]}"
        RESULTS.append(dict(id=tid, level=level, case=case, expected=expected, actual=str(actual), status=status))
    for r in RESULTS: print(f"{r['id']:4} {r['status']:4} | {r['case'][:70]} | {r['actual'][:90]}")
    print(collections.Counter(r["status"] for r in RESULTS))
    files = ["app.py", "retailpulse_pipeline.py", "run_corrected_pipeline.py", "run_tests.py", "data/train.csv"]
    hashes = {f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12] for f in files if os.path.exists(f)}
    json.dump(dict(results=RESULTS, file_hashes=hashes), open("test_results.json", "w"), indent=1)

if __name__ == "__main__":
    main()
