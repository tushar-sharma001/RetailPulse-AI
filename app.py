import os
import json
import subprocess
from datetime import datetime, timezone
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ----------------------------------------------------
# Page Configuration
# ----------------------------------------------------

st.set_page_config(
    page_title="RetailPulse AI",
    page_icon="assets/logo_icon.png",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------
# Custom Styling
# ----------------------------------------------------

st.markdown("""
<style>

/* Main app */
.main{
    background-color:#F8FAFC;
}

/* Remove Streamlit padding */
.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
    padding-left:2rem;
    padding-right:2rem;
}

/* Sidebar */
section[data-testid="stSidebar"]{
    background:#FFFFFF;
    border-right:1px solid #E5E7EB;
}

/* Headers */
h1{
    color:#0F172A;
    font-weight:700;
}

h2{
    color:#1E293B;
}

h3{
    color:#334155;
}

/* Metric Cards */
div[data-testid="metric-container"]{
    background:white;
    border:1px solid #E2E8F0;
    padding:18px;
    border-radius:14px;
    box-shadow:0 1px 6px rgba(0,0,0,.05);
}

/* Dataframes */
div[data-testid="stDataFrame"]{
    border-radius:12px;
}

/* Buttons */
.stButton>button{
    border-radius:8px;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# Load Data
# ----------------------------------------------------

@st.cache_data
def load_data():

    sales = pd.read_csv(
        "data/train.csv",
        parse_dates=[
            "Order Date",
            "Ship Date"
        ],
        dayfirst=True
    )

    forecast = pd.read_csv(
        "outputs/future_forecast.csv"
    )

    forecast["Forecast Month"] = pd.to_datetime(
        forecast["Forecast Month"]
    )

    forecast.rename(
        columns={
            "Forecast Month":"Date",
            "Predicted Sales":"Forecast"
        },
        inplace=True
    )

    segment_forecasts = pd.read_csv(
        "outputs/segment_forecasts.csv",
        parse_dates=["Date"]
    )

    anomalies = pd.read_csv(
        "outputs/weekly_anomalies.csv",
        parse_dates=["Order Date"]
    )

    clusters = pd.read_csv(
        "outputs/product_clusters.csv"
    )

    comparison = pd.read_csv(
        "outputs/model_comparison.csv"
    )

    return (
        sales,
        forecast,
        segment_forecasts,
        anomalies,
        clusters,
        comparison
    )


(
    sales,
    forecast,
    segment_forecasts,
    anomalies,
    clusters,
    comparison
) = load_data()

# ----------------------------------------------------
# Helper: validate the model comparison dataframe
# ----------------------------------------------------
# `outputs/model_comparison.csv` is expected to hold forecasting-model
# evaluation results with columns: Model, MAE, RMSE, MAPE
# If that file instead contains something else (e.g. an anomaly-detection
# method comparison with columns like "Method" / "Anomalies Detected"),
# calling comparison["RMSE"].idxmin() raises a KeyError and crashes the app.
# We validate up front and show a clear, non-fatal warning instead.

REQUIRED_COMPARISON_COLUMNS = ["Model", "MAE", "RMSE", "MAPE"]


def validate_comparison_df(df: pd.DataFrame) -> bool:
    """Return True if df has the columns required for model comparison."""
    return all(col in df.columns for col in REQUIRED_COMPARISON_COLUMNS)


def get_best_model_row(df: pd.DataFrame):
    """Safely return the row with the lowest RMSE, or None if unavailable."""
    if not validate_comparison_df(df) or df.empty:
        return None
    return df.loc[df["RMSE"].idxmin()]


comparison_is_valid = validate_comparison_df(comparison)


# ----------------------------------------------------
# Deployment verification: inspect the running checkout
# ----------------------------------------------------

def get_deployment_info():
    """Read Git metadata from the environment running this Streamlit app.

    This reports the checkout visible to the running process. It does not
    independently prove that a hosting provider has finished deploying it.
    """
    repo_dir = os.path.dirname(os.path.abspath(__file__))

    def git(*args):
        try:
            result = subprocess.run(
                ["git", "-C", repo_dir, *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            return result.stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            return None

    commit_sha = git("rev-parse", "HEAD")
    status_output = git("status", "--porcelain")
    return {
        "repository": git("remote", "get-url", "origin"),
        "branch": git("branch", "--show-current"),
        "commit_sha": commit_sha,
        "commit_short_sha": commit_sha[:7] if commit_sha else None,
        "commit_message": git("log", "-1", "--format=%s"),
        "commit_timestamp": git("log", "-1", "--format=%cI"),
        "working_tree": (
            "clean" if status_output == "" else
            "modified" if status_output is not None else
            "unavailable"
        ),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "verification_scope": (
            "Git metadata read from the checkout running this Streamlit process. "
            "Compare commit_sha with the intended GitHub commit to verify deployment."
        ),
    }


# ----------------------------------------------------
# Sidebar
# ----------------------------------------------------

with st.sidebar:

    st.image(
    "assets/logo.png",
    width=220
    )

    st.divider()

    page = st.radio(

        "Navigation",

        [

            "Home",

            "Executive Dashboard",

            "Forecast Explorer",

            "Anomaly Detection",

            "Demand Segmentation",

            "Model Performance"

        ]

    )

    st.divider()

    st.markdown(
        """
**Dataset**

• 9,800 Order Lines

• 3 Categories

• 4 Regions

• 2015–2018
"""
    )

    st.divider()

    st.caption("Version 1.0")

    # This panel reports the Git checkout visible to the running app.
    # A missing SHA means the hosting environment did not expose Git metadata.
    with st.expander("Deployment verification", expanded=False):
        deployment_info = get_deployment_info()

        st.caption("Runtime checkout evidence")
        if deployment_info["commit_sha"]:
            st.success("Git commit metadata detected")
            st.code(deployment_info["commit_sha"], language=None)
        else:
            st.warning(
                "Git commit SHA is unavailable in this runtime. "
                "The host may have omitted the .git directory or Git executable."
            )

        st.write("**Repository:**", deployment_info["repository"] or "Unavailable")
        st.write("**Branch:**", deployment_info["branch"] or "Unavailable")
        st.write("**Commit:**", deployment_info["commit_message"] or "Unavailable")
        st.write("**Commit time:**", deployment_info["commit_timestamp"] or "Unavailable")
        st.write("**Working tree:**", deployment_info["working_tree"] or "Unavailable")
        st.write("**Checked at (UTC):**", deployment_info["checked_at_utc"])
        st.caption(deployment_info["verification_scope"])

        st.download_button(
            "Download verification evidence (JSON)",
            data=json.dumps(deployment_info, indent=2),
            file_name="retailpulse-deployment-evidence.json",
            mime="application/json",
        )


# ----------------------------------------------------
# Home
# ----------------------------------------------------

if page == "Home":

    st.title("RetailPulse AI")

    st.markdown(
        """
### AI-Powered Sales Forecasting & Demand Intelligence Platform

RetailPulse AI is an end-to-end analytics solution that helps businesses forecast sales,
identify unusual demand patterns, segment products based on purchasing behaviour,
and support inventory planning using machine learning.
"""
    )

    st.divider()

    c1,c2,c3,c4 = st.columns(4)

    c1.metric(
        "Orders",
        f"{sales['Order ID'].nunique():,}"
    )

    c2.metric(
        "Customers",
        f"{sales['Customer ID'].nunique():,}"
    )

    c3.metric(
        "Products",
        f"{sales['Product ID'].nunique():,}"
    )

    c4.metric(
        "Total Sales",
        f"${sales['Sales'].sum():,.0f}"
    )

    st.divider()

    left,right = st.columns([2,1])

    with left:

        st.subheader("Platform Capabilities")

        st.markdown("""

- Sales Trend Analysis

- Time Series Forecasting

- Demand Forecasting

- Anomaly Detection

- Product Demand Segmentation

- Executive Business Dashboard

- Interactive Visual Analytics

        """)

    with right:

        st.subheader("Technology Stack")

        st.markdown("""

        Python

        Streamlit

        Pandas

        Plotly

        XGBoost

        Prophet

        SARIMA

        Scikit-learn

        """)

# ----------------------------------------------------
# Executive Dashboard
# ----------------------------------------------------

elif page == "Executive Dashboard":

    st.title("Executive Dashboard")

    st.caption(
        "Monitor sales performance, customer activity and demand trends."
    )

    st.divider()


    # -----------------------------
    # Filters
    # -----------------------------

    col1, col2 = st.columns(2)

    with col1:

        selected_region = st.selectbox(

            "Region",

            ["All"] +
            sorted(sales["Region"].unique())

        )

    with col2:

        selected_category = st.selectbox(

            "Category",

            ["All"] +
            sorted(sales["Category"].unique())

        )

    filtered_sales = sales.copy()

    if selected_region != "All":

        filtered_sales = filtered_sales[
            filtered_sales["Region"] == selected_region
        ]

    if selected_category != "All":

        filtered_sales = filtered_sales[
            filtered_sales["Category"] == selected_category
        ]


    # -----------------------------
    # KPI Calculations
    # -----------------------------

    total_sales = filtered_sales["Sales"].sum()

    total_orders = filtered_sales["Order ID"].nunique()

    total_customers = filtered_sales["Customer ID"].nunique()

    total_products = filtered_sales["Product ID"].nunique()

    # average order value = total sales divided by the number of DISTINCT orders in the selection
    orders_in_view = filtered_sales["Order ID"].nunique()
    average_order = (
        filtered_sales["Sales"].sum() / orders_in_view
    ) if orders_in_view else 0.0

    average_shipping = (

        filtered_sales["Ship Date"]

        -

        filtered_sales["Order Date"]

    ).dt.days.mean()

    yearly_sales = (

        filtered_sales

        .groupby(

            filtered_sales["Order Date"].dt.year

        )["Sales"]

        .sum()

    )

    if len(yearly_sales) >= 2:

        growth = (

            yearly_sales.iloc[-1]

            -

            yearly_sales.iloc[-2]

        ) / yearly_sales.iloc[-2] * 100

    else:

        growth = 0


    # -----------------------------
    # KPI Cards
    # -----------------------------

    c1, c2, c3 = st.columns(3)

    c4, c5, c6 = st.columns(3)

    c1.metric(

        "Total Sales",

        f"${total_sales:,.0f}"

    )

    c2.metric(

        "Orders",

        f"{total_orders:,}"

    )

    c3.metric(

        "Customers",

        f"{total_customers:,}"

    )

    c4.metric(

        "Products",

        f"{total_products:,}"

    )

    c5.metric(

        "Average Order Value",

        f"${average_order:.2f}",

        help="Total sales divided by the number of distinct orders in the selection"

    )

    c6.metric(

        "Sales Growth",

        f"{growth:.2f}%"

    )

    st.divider()

    # -----------------------------
    # Monthly Sales Trend
    # -----------------------------

    monthly_sales = (

        filtered_sales

        .groupby(

            pd.Grouper(

                key="Order Date",

                freq="ME"

            )

        )["Sales"]

        .sum()

        .reset_index()

    )

    fig = px.line(

        monthly_sales,

        x="Order Date",

        y="Sales",

        markers=True,

        title="Monthly Sales Trend"

    )

    fig.update_layout(

        template="plotly_white",

        title_x=0.5,

        height=450

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

    left, right = st.columns(2)

    with left:

        region_sales = (

            filtered_sales

            .groupby("Region")["Sales"]

            .sum()

            .reset_index()

        )

        fig = px.bar(

            region_sales,

            x="Region",

            y="Sales",

            color="Region",

            title="Sales by Region"

        )

        fig.update_layout(

            template="plotly_white",

            showlegend=False

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    with right:

        category_sales = (

            filtered_sales

            .groupby("Category")["Sales"]

            .sum()

            .reset_index()

        )

        fig = px.pie(

            category_sales,

            names="Category",

            values="Sales",

            hole=0.45,

            title="Sales by Category"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    st.subheader("Top Performing Products")

    top_products = (

        filtered_sales

        .groupby("Product Name")["Sales"]

        .sum()

        .sort_values(

            ascending=False

        )

        .head(10)

        .reset_index()

    )

    fig = px.bar(

        top_products,

        x="Sales",

        y="Product Name",

        orientation="h",

        color="Sales"

    )

    fig.update_layout(

        template="plotly_white",

        yaxis=dict(

            categoryorder="total ascending"

        ),

        height=500

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

    st.subheader("Executive Insights")

    best_region = (

        filtered_sales

        .groupby("Region")["Sales"]

        .sum()

        .idxmax()

    )

    best_category = (

        filtered_sales

        .groupby("Category")["Sales"]

        .sum()

        .idxmax()

    )

    shipping_days = round(

        average_shipping,

        1

    )

    st.info(

f"""

### Business Summary

**Top Region**

{best_region}

**Top Category**

{best_category}

**Average Shipping Time**

{shipping_days} Days

**Recommendation**

Increase inventory allocation for high-performing categories while maintaining additional stock ahead of seasonal demand periods.

"""

    )


# ----------------------------------------------------
# Forecast Explorer
# ----------------------------------------------------

elif page == "Forecast Explorer":

    st.title("Forecast Explorer")

    st.caption(
        "Analyze future sales forecasts and compare model performance."
    )

    st.divider()

    # -----------------------------
    # Forecast Controls
    # -----------------------------

    left, right = st.columns(2)

    with left:

        forecast_type = st.selectbox(

            "Forecast Level",

            [

                "Overall Sales",

                "Category",

                "Region"

            ]

        )

    with right:

        horizon = st.slider(

            "Forecast Horizon",

            min_value=1,

            max_value=3,

            value=3

        )

    # -----------------------------
    # Overall Forecast
    # -----------------------------

    if forecast_type == "Overall Sales":

        forecast_df = forecast.head(horizon)

        fig = px.line(

            forecast_df,

            x="Date",

            y="Forecast",

            markers=True,

            title="Sales Forecast"

        )

        fig.update_layout(

            template="plotly_white",

            title_x=0.5,

            height=450

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    elif forecast_type == "Category":

        category = st.selectbox(

            "Category",

            sorted(

                sales["Category"].unique()

            )

        )

        forecast_df = (

            segment_forecasts[

                segment_forecasts["Segment"] == category

            ]

            .head(horizon)

        )

        fig = px.line(

            forecast_df,

            x="Date",

            y="Forecast",

            markers=True,

            title=f"{category} Forecast"

        )

        fig.update_layout(

            template="plotly_white",

            title_x=0.5,

            height=450

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    else:

        region = st.selectbox(

            "Region",

            sorted(

                sales["Region"].unique()

            )

        )

        forecast_df = (

            segment_forecasts[

                segment_forecasts["Segment"] == region

            ]

            .head(horizon)

        )

        fig = px.line(

            forecast_df,

            x="Date",

            y="Forecast",

            markers=True,

            title=f"{region} Forecast"

        )

        fig.update_layout(

            template="plotly_white",

            title_x=0.5,

            height=450

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    st.divider()

    # Guard against a forecast horizon shorter than 3 rows too, not just
    # the model_comparison issue - avoids a similar IndexError.
    metric_cols = st.columns(3)

    for i, label in enumerate(["Month 1", "Month 2", "Month 3"]):

        with metric_cols[i]:

            if i < len(forecast_df):

                st.metric(

                    label,

                    f"${forecast_df.iloc[i]['Forecast']:,.0f}"

                )

            else:

                st.metric(label, "N/A")

    if forecast_type != "Overall Sales":

        st.caption(
            "Category and region forecasts use the same method as the overall forecast "
            "but were not validated separately. They are indicative only and do not add "
            "up to the overall forecast."
        )

    st.subheader("Forecast Results")

    st.dataframe(

        forecast_df,

        use_container_width=True,

        hide_index=True

    )

    st.subheader("Model Performance")

    st.dataframe(

        comparison,

        use_container_width=True,

        hide_index=True

    )

    if comparison_is_valid:

        best_row = get_best_model_row(comparison)

        st.info(

f"""

### Recommended Model

**{best_row['Model']}**

MAE : {best_row['MAE']:.2f}

RMSE : {best_row['RMSE']:.2f}

MAPE : {best_row['MAPE']:.2f}%

This model had the lowest pooled RMSE in the rolling-origin evaluation (1 to 3 months ahead).

"""

        )

    else:

        st.warning(

            "The file `outputs/model_comparison.csv` doesn't contain the "

            f"expected forecasting-model columns {REQUIRED_COMPARISON_COLUMNS}. "

            "It currently has: "

            f"{list(comparison.columns)}. "

            "This usually means the wrong file was saved to that path "

            "(e.g. an anomaly-detection summary instead of the SARIMA/"

            "Prophet/XGBoost comparison). Regenerate `outputs/model_comparison.csv` "

            "from your forecasting evaluation step."

        )

    st.download_button(

        label="Download Forecast",

        data=forecast_df.to_csv(index=False),

        file_name="forecast.csv",

        mime="text/csv"

    )

# ----------------------------------------------------
# Anomaly Detection
# ----------------------------------------------------

elif page == "Anomaly Detection":

    st.title("Anomaly Detection")

    st.caption(
        "Identify unusual sales spikes and drops using machine learning."
    )

    st.divider()

    total_anomalies = len(anomalies)

    highest_sale = anomalies["Sales"].max()

    lowest_sale = anomalies["Sales"].min()

    average_sale = anomalies["Sales"].mean()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Weeks Flagged",
        total_anomalies
    )

    c2.metric(
        "Highest Spike",
        f"${highest_sale:,.0f}"
    )

    c3.metric(
        "Lowest Sale",
        f"${lowest_sale:,.0f}"
    )

    c4.metric(
        "Average Flagged Week",
        f"${average_sale:,.0f}"
    )

    st.divider()

    weekly_sales = (

        sales

        .groupby(

            pd.Grouper(

                key="Order Date",

                freq="W"

            )

        )["Sales"]

        .sum()

        .reset_index()

    )

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=weekly_sales["Order Date"],

            y=weekly_sales["Sales"],

            mode="lines",

            name="Weekly Sales",

            line=dict(width=3)

        )

    )

    fig.add_trace(

        go.Scatter(

            x=anomalies["Order Date"],

            y=anomalies["Sales"],

            mode="markers",

            marker=dict(

                color="#DC2626",

                size=10

            ),

            name="Flagged weeks"

        )

    )

    fig.update_layout(

        template="plotly_white",

        title="Weekly Sales with Flagged Weeks (Isolation Forest)",

        title_x=0.5,

        height=500

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

    st.subheader("Flagged Weeks")

    display = anomalies.copy()

    display["Order Date"] = display["Order Date"].dt.strftime(
        "%d %b %Y"
    )

    st.dataframe(

        display,

        use_container_width=True,

        hide_index=True

    )

    st.download_button(

        "Download Anomaly Report",

        anomalies.to_csv(index=False),

        "weekly_anomalies.csv",

        "text/csv"

    )

    st.subheader("Business Interpretation")

    st.info("""

### Key Observations

• Isolation Forest was set to flag about 8% of weeks, so the number of flagged weeks follows from that setting.

• A flag marks an unusual week for review. It does not say why the week was unusual.

• Possible causes to check include promotions, holiday periods, bulk orders or stock shortages.

• No independent review of flagged and unflagged weeks has been done, so detection accuracy is not known.

""")

    left, right = st.columns(2)

    with left:

        st.subheader("Sales Distribution")

        fig = px.histogram(

            weekly_sales,

            x="Sales",

            nbins=25,

            title="Distribution of Weekly Sales"

        )

        fig.update_layout(

            template="plotly_white"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    with right:

        st.subheader("Monthly Anomaly Count")

        anomaly_month = anomalies.copy()

        anomaly_month["Month"] = anomaly_month["Order Date"].dt.month_name()

        monthly_count = (

            anomaly_month

            .groupby("Month")

            .size()

            .reset_index(name="Count")

        )

        fig = px.bar(

            monthly_count,

            x="Month",

            y="Count",

            color="Count",

            title="Flagged Weeks by Month"

        )

        fig.update_layout(

            template="plotly_white"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

# ----------------------------------------------------
# Demand Segmentation
# ----------------------------------------------------

elif page == "Demand Segmentation":

    st.title("Demand Segmentation")

    st.caption(
        "Understand product demand patterns and identify inventory strategies."
    )

    st.divider()

    total_subcategories = clusters["Sub-Category"].nunique()

    total_segments = clusters["Demand_Segment"].nunique()

    total_sales = clusters["Total_Sales"].sum()

    avg_order = clusters["Avg_Order_Value"].mean()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Sub Categories",
        total_subcategories
    )

    c2.metric(
        "Demand Segments",
        total_segments
    )

    c3.metric(
        "Total Sales",
        f"${total_sales:,.0f}"
    )

    c4.metric(
        "Mean of 17 Subcategory Averages",
        f"${avg_order:.2f}",
        help="Each subcategory's average is its sales per order line. Every subcategory counts equally, so this is not the all-lines average ($2,261,536.78 / 9,800 = $230.77) and not sales per order."
    )

    st.divider()

    st.subheader("Product Demand Map")

    fig = px.scatter(

        clusters,

        x="PC1",

        y="PC2",

        color="Demand_Segment",

        size="Total_Sales",

        hover_name="Sub-Category",

        hover_data=[

            "Growth_Rate",

            "Avg_Order_Value"

        ]

    )

    fig.update_layout(

        template="plotly_white",

        title="Demand Segment Distribution",

        title_x=0.5,

        xaxis_title="Cluster Projection",

        yaxis_title="Cluster Projection",

        height=550

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

    left, right = st.columns(2)

    with left:

        segment_count = (

            clusters["Demand_Segment"]

            .value_counts()

            .reset_index()

        )

        segment_count.columns = [

            "Segment",

            "Products"

        ]

        fig = px.bar(

            segment_count,

            x="Segment",

            y="Products",

            color="Segment",

            title="Products by Demand Segment"

        )

        fig.update_layout(

            template="plotly_white",

            showlegend=False

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    with right:

        fig = px.pie(

            segment_count,

            names="Segment",

            values="Products",

            hole=0.45,

            title="Demand Segment Share"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    st.subheader("Product Classification")

    display = clusters.copy()

    display = display.sort_values(

        "Demand_Segment"

    )

    st.dataframe(

        display,

        use_container_width=True,

        hide_index=True

    )

    st.subheader("Proposed Stocking Approaches")

    st.caption(
        "These are proposals based on revenue, growth and variability only. "
        "The data has neither units sold nor stock on hand, so it cannot show how much "
        "stock to hold. Check each proposal against unit and inventory data before use."
    )

    st.markdown("""
| Segment | Proposed approach |
|---------|-------------------|
| Core Revenue Drivers | Consider high inventory and priority replenishment. |
| Fast Growing Products | Consider increasing stock gradually and monitoring growth. |
| Lower-Revenue Subcategories | Consider lean stock and a review of the product range. |
| Premium High-Value Products | Consider moderate stock with close monitoring. |
""")

    st.download_button(

        "Download Segmentation Report",

        clusters.to_csv(index=False),

        file_name="product_segments.csv",

        mime="text/csv"

    )

    st.info("""

### Executive Summary

The segments group sub-categories by revenue, revenue growth, variability and
average sales per order line. They show where planners may want to look first.

Units sold and stock on hand are not in the data, so they are needed before
any stock level or purchase budget is set.

""")

# ----------------------------------------------------
# Model Performance
# ----------------------------------------------------

elif page == "Model Performance":

    st.title("Model Performance")

    st.caption(
        "Compare forecasting models and identify the best model for deployment."
    )

    st.divider()

    if not comparison_is_valid:

        st.error(

            "Cannot display model performance: `outputs/model_comparison.csv` "

            f"is missing the required columns {REQUIRED_COMPARISON_COLUMNS}. "

            "It currently has: "

            f"{list(comparison.columns)}. "

            "This file should contain forecasting-model evaluation results "

            "(SARIMA / Prophet / XGBoost), not the anomaly-detection method "

            "comparison. Please regenerate it from your model evaluation "

            "script and re-deploy."

        )

        st.subheader("Current contents of model_comparison.csv")

        st.dataframe(

            comparison,

            use_container_width=True,

            hide_index=True

        )

        st.stop()

    best_model_row = get_best_model_row(comparison)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Selected Model",
        best_model_row["Model"]
    )

    c2.metric(
        "MAE",
        f"{best_model_row['MAE']:.2f}"
    )

    c3.metric(
        "RMSE",
        f"{best_model_row['RMSE']:.2f}"
    )

    c4.metric(
        "MAPE",
        f"{best_model_row['MAPE']:.2f}%"
    )

    st.divider()

    st.subheader("Forecast Accuracy Comparison")

    ranking = comparison.sort_values(
        "RMSE"
    )

    st.dataframe(

        ranking,

        use_container_width=True,

        hide_index=True

    )

    left, right = st.columns(2)

    with left:

        fig = px.bar(

            ranking,

            x="Model",

            y="RMSE",

            color="Model",

            title="RMSE Comparison"

        )

        fig.update_layout(

            template="plotly_white",

            showlegend=False

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    with right:

        fig = px.bar(

            ranking,

            x="Model",

            y="MAE",

            color="Model",

            title="MAE Comparison"

        )

        fig.update_layout(

            template="plotly_white",

            showlegend=False

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    fig = px.line(

        ranking,

        x="Model",

        y="MAPE",

        markers=True,

        title="MAPE Comparison"

    )

    fig.update_layout(

        template="plotly_white",

        title_x=0.5,

        height=420

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

    if os.path.exists("outputs/model_comparison_by_horizon.csv"):

        st.subheader("Errors by Forecast Horizon")

        st.dataframe(
            pd.read_csv("outputs/model_comparison_by_horizon.csv"),
            use_container_width=True,
            hide_index=True
        )

    st.subheader("Model Ranking")

    leaderboard = ranking.copy()

    leaderboard.insert(

        0,

        "Rank",

        range(

            1,

            len(leaderboard)+1

        )

    )

    st.dataframe(

        leaderboard,

        use_container_width=True,

        hide_index=True

    )

    st.subheader("Deployment Recommendation")

    st.success(

f"""

### Recommended Production Model

**{best_model_row['Model']}**

This model had the lowest pooled RMSE when every model forecast 1, 2 and 3 months
ahead from each of 8 forecast origins (March to December 2018 targets), using only
the data available at each origin.

The differences between the top models are small and rest on 8 origins, so treat
the ranking as indicative.

"""

    )

    with st.expander("Model Overview"):

        st.markdown("""

### SARIMA

A statistical forecasting model that captures trend and seasonality.
Best suited for stable historical time series.

---

### Prophet

A forecasting framework developed for business time series with
strong seasonal behaviour and holiday effects.

---

### XGBoost

A machine learning model capable of learning complex nonlinear
relationships using engineered time-series features.

---
### Seasonal naive (baseline)
Forecasts each month as the sales of the same month last year.
A model should beat this simple rule to be worth using.

""")

    st.download_button(

        "Download Model Evaluation",

        ranking.to_csv(index=False),

        file_name="model_performance.csv",

        mime="text/csv"

    )

st.divider()

st.caption(
    "RetailPulse AI • AI-Powered Sales Forecasting & Demand Intelligence • Built with Python, Streamlit, XGBoost, Prophet, SARIMA and Plotly"
)
