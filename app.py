import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Unlox Retail Analytics & AI Forecasting System",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_data():
    df = pd.read_csv("Retail_Sales_Data_Unlox.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)
    return df


df = load_data()

# Sidebar Decision-Support Filters
st.sidebar.title("🎛️ Decision Support Filters")
min_date, max_date = df["Date"].min().date(), df["Date"].max().date()
date_range = st.sidebar.date_input(
    "Select Date Range", [min_date, max_date], min_value=min_date, max_value=max_date
)

regions = st.sidebar.multiselect(
    "Select Region",
    options=sorted(df["Region"].unique()),
    default=sorted(df["Region"].unique()),
)
stores = st.sidebar.multiselect(
    "Select Store Location",
    options=sorted(df["Store_Location"].unique()),
    default=sorted(df["Store_Location"].unique()),
)
categories = st.sidebar.multiselect(
    "Select Product Category",
    options=sorted(df["Product_Category"].unique()),
    default=sorted(df["Product_Category"].unique()),
)

start_d = date_range[0] if len(date_range) > 0 else min_date
end_d = date_range[1] if len(date_range) > 1 else max_date

mask = (
    (df["Date"].dt.date >= start_d)
    & (df["Date"].dt.date <= end_d)
    & (df["Region"].isin(regions))
    & (df["Store_Location"].isin(stores))
    & (df["Product_Category"].isin(categories))
)
filtered_df = df[mask]

# Executive Header & KPI Metrics
st.title("📊 Retail Sales Analytics & AI-Powered Forecasting System")
st.markdown(
    "Executive Decision-Support Tool | Historical Sales Intelligence, K-Means Store Clustering & Time-Series Revenue Forecasting"
)

if filtered_df.empty:
    st.warning("No records match the current filter selection. Please adjust the sidebar filters.")
    st.stop()

col1, col2, col3, col4, col5 = st.columns(5)
total_rev = filtered_df["Revenue"].sum()
gross_sales = filtered_df["Total_Sales"].sum()
total_units = filtered_df["Units_Sold"].sum()
avg_ticket = filtered_df["Revenue"].mean()
avg_rating = filtered_df["Store_Rating"].mean()

col1.metric("Net Revenue", f"₹{total_rev/1e9:.2f}B")
col2.metric("Gross Sales", f"₹{gross_sales/1e9:.2f}B")
col3.metric("Total Units Sold", f"{total_units:,}")
col4.metric("Avg Ticket Size", f"₹{avg_ticket:,.0f}")
col5.metric("Avg Store Rating", f"{avg_rating:.2f} ⭐")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📈 Sales Trends & Growth Drivers",
        "🏪 AI Store Segmentation",
        "🔮 Time-Series Revenue Forecasting",
        "💡 Margin & Discount Simulator",
    ]
)

# TAB 1: EDA & Growth Drivers
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        monthly_rev = filtered_df.groupby("YearMonth")["Revenue"].sum().reset_index()
        fig_m = px.line(
            monthly_rev,
            x="YearMonth",
            y="Revenue",
            markers=True,
            title="Monthly Net Revenue Trajectory",
            labels={"Revenue": "Net Revenue (₹)", "YearMonth": "Month"},
        )
        st.plotly_chart(fig_m, use_container_width=True)

    with c2:
        cat_sub = (
            filtered_df.groupby(["Product_Category", "Product_Subcategory"])["Revenue"]
            .sum()
            .reset_index()
        )
        fig_sun = px.sunburst(
            cat_sub,
            path=["Product_Category", "Product_Subcategory"],
            values="Revenue",
            title="Revenue Hierarchy: Category & Subcategory Breakdown",
        )
        st.plotly_chart(fig_sun, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        store_rev = (
            filtered_df.groupby(["Store_Location", "Region"])["Revenue"]
            .sum()
            .reset_index()
            .sort_values("Revenue", ascending=True)
        )
        fig_s = px.bar(
            store_rev,
            x="Revenue",
            y="Store_Location",
            color="Region",
            orientation="h",
            title="Net Revenue by Store Location & Region",
        )
        st.plotly_chart(fig_s, use_container_width=True)

    with c4:
        disc_impact = (
            filtered_df.groupby("Discount_Percentage")
            .agg(Avg_Revenue=("Revenue", "mean"), Avg_Units=("Units_Sold", "mean"))
            .reset_index()
        )
        fig_d = px.bar(
            disc_impact,
            x="Discount_Percentage",
            y="Avg_Revenue",
            title="Discount Tier Impact on Average Transaction Revenue",
            labels={"Discount_Percentage": "Discount (%)", "Avg_Revenue": "Avg Net Revenue (₹)"},
        )
        st.plotly_chart(fig_d, use_container_width=True)

# TAB 2: Unsupervised Store Segmentation
with tab2:
    st.subheader("Unsupervised K-Means Store Clustering")
    k_clusters = st.slider("Select Number of Store Clusters (K)", min_value=2, max_value=4, value=3)

    rev_23 = df[df["Year"] == 2023].groupby("Store_ID")["Revenue"].sum()
    rev_24 = df[df["Year"] == 2024].groupby("Store_ID")["Revenue"].sum()
    yoy_s = ((rev_24 - rev_23) / rev_23 * 100).rename("YoY_Growth_%")

    s_kpis = (
        df.groupby(["Store_ID", "Store_Location", "Region"])
        .agg(
            Total_Revenue=("Revenue", "sum"),
            Total_Units=("Units_Sold", "sum"),
            Avg_Txn_Rev=("Revenue", "mean"),
            Promo_Rate=("Promotion_Applied", lambda x: (x == "Yes").mean() * 100),
            Returning_Rate=("Customer_Type", lambda x: (x == "Returning").mean() * 100),
            Avg_Stock=("Stock_On_Hand", "mean"),
            Avg_Rating=("Store_Rating", "mean"),
        )
        .reset_index()
        .merge(yoy_s, on="Store_ID")
    )

    feat_cols = [
        "Total_Revenue",
        "Avg_Txn_Rev",
        "Total_Units",
        "Promo_Rate",
        "Returning_Rate",
        "Avg_Stock",
        "Avg_Rating",
        "YoY_Growth_%",
    ]
    X_sc = StandardScaler().fit_transform(s_kpis[feat_cols])
    km = KMeans(n_clusters=k_clusters, random_state=42, n_init=20)
    s_kpis["Cluster"] = "Segment " + km.fit_predict(X_sc).astype(str)

    fig_seg = px.scatter(
        s_kpis,
        x="Total_Revenue",
        y="Avg_Txn_Rev",
        size="Total_Units",
        color="Cluster",
        hover_name="Store_Location",
        text="Store_Location",
        title="Store Segments: Total Revenue vs. Average Ticket Value",
    )
    fig_seg.update_traces(textposition="top center")
    st.plotly_chart(fig_seg, use_container_width=True)
    st.dataframe(s_kpis.sort_values("Total_Revenue", ascending=False), use_container_width=True)

# TAB 3: Time-Series Revenue Forecasting
with tab3:
    st.subheader("AI-Powered Time-Series Revenue Forecasting")
    horizon = st.slider("Select Forecast Horizon (Months Ahead)", min_value=3, max_value=12, value=6)

    m_series = filtered_df.groupby(filtered_df["Date"].dt.to_period("M"))["Revenue"].sum().to_timestamp()
    if len(m_series) < 14:
        st.info("Please select a date range spanning at least 14 months to enable seasonal SARIMA forecasting.")
    else:
        m_series.index.freq = "MS"
        days_in_m = m_series.index.days_in_month
        daily_rate = m_series / days_in_m

        sarima_mod = SARIMAX(daily_rate, order=(1, 0, 1), seasonal_order=(0, 1, 0, 12)).fit(disp=False)
        hw_mod = ExponentialSmoothing(daily_rate, trend="add", damped_trend=True, seasonal=None).fit()

        fut_dates = pd.date_range(m_series.index[-1] + pd.DateOffset(months=1), periods=horizon, freq="MS")
        fut_days = fut_dates.days_in_month

        sarima_res = sarima_mod.get_forecast(horizon)
        sarima_fc = sarima_res.predicted_mean * fut_days
        sarima_ci = sarima_res.conf_int()
        hw_fc = hw_mod.forecast(horizon) * fut_days

        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Scatter(x=m_series.index, y=m_series.values, mode="lines+markers", name="Historical Net Revenue")
        )
        fig_fc.add_trace(
            go.Scatter(x=fut_dates, y=sarima_fc.values, mode="lines+markers", name="SARIMA Calendar Forecast")
        )
        fig_fc.add_trace(
            go.Scatter(
                x=fut_dates,
                y=hw_fc.values,
                mode="lines+markers",
                name="Holt-Winters Forecast",
                line=dict(dash="dash"),
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=list(fut_dates) + list(fut_dates[::-1]),
                y=list(sarima_ci.iloc[:, 1] * fut_days) + list((sarima_ci.iloc[:, 0] * fut_days)[::-1]),
                fill="toself",
                fillcolor="rgba(230,57,70,0.18)",
                line=dict(color="rgba(255,255,255,0)"),
                name="95% Confidence Interval",
            )
        )
        fig_fc.update_layout(
            title=f"{horizon}-Month Future Revenue Projection", xaxis_title="Date", yaxis_title="Net Revenue (₹)"
        )
        st.plotly_chart(fig_fc, use_container_width=True)

        fc_out = pd.DataFrame(
            {
                "Forecast_Month": fut_dates.strftime("%Y-%m"),
                "Calendar_Days": fut_days,
                "SARIMA_Forecast": sarima_fc.values.round(2),
                "Holt_Winters_Forecast": hw_fc.values.round(2),
                "Lower_95_CI": (sarima_ci.iloc[:, 0] * fut_days).values.round(2),
                "Upper_95_CI": (sarima_ci.iloc[:, 1] * fut_days).values.round(2),
            }
        )
        st.dataframe(fc_out, use_container_width=True)
        st.download_button(
            label="📥 Download Forecast Table (CSV)",
            data=fc_out.to_csv(index=False).encode("utf-8"),
            file_name="retail_revenue_forecast.csv",
            mime="text/csv",
        )

# TAB 4: Margin & Discount Simulator
with tab4:
    st.subheader("Promotional Discount Cap Simulator")
    st.markdown(
        "Because historical unit volume shows zero elasticity across discount tiers (~25 units/order), capping maximum discounts directly recovers net revenue."
    )
    max_disc_cap = st.slider("Set Maximum Allowed Discount Cap (%)", min_value=0, max_value=20, value=10, step=5)
    sim_disc = np.minimum(filtered_df["Discount_Percentage"], max_disc_cap)
    projected_rev = (filtered_df["Total_Sales"] * (1 - sim_disc / 100.0)).sum()
    rev_gain = projected_rev - total_rev
    st.metric("Simulated Net Revenue", f"₹{projected_rev/1e9:.2f}B", delta=f"+₹{rev_gain/1e9:.2f}B Recovered Margin")