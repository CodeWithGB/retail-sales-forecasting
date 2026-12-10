import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8


def main():
    print("=" * 70)
    print("RETAIL ANALYTICS & AI-POWERED SALES FORECASTING SYSTEM")
    print("=" * 70)

    # ---------------------------------------------------------
    # PHASE 1: DATA LOADING, VALIDATION & EXPLORATORY ANALYSIS
    # ---------------------------------------------------------
    df = pd.read_csv("Retail_Sales_Data_Unlox.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["YearMonth"] = df["Date"].dt.to_period("M")

    print(f"\n[1] Dataset Loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"    Date Range    : {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"    Missing Values: {df.isnull().sum().sum()} | Duplicates: {df.duplicated().sum()}")

    total_gross = df["Total_Sales"].sum()
    total_rev = df["Revenue"].sum()
    total_units = df["Units_Sold"].sum()
    print(f"    Gross Sales   : {total_gross:,.2f}")
    print(f"    Net Revenue   : {total_rev:,.2f}")
    print(f"    Total Units   : {total_units:,}")
    print(f"    Avg Ticket    : {df['Revenue'].mean():,.2f} (Median: {df['Revenue'].median():,.2f})")

    # Generate Phase 1 EDA Chart
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=150)
    fig.suptitle("Phase 1: Exploratory Data Analysis, Seasonal Trends & Revenue Drivers (2023–2024)", fontsize=16, fontweight="bold", y=0.98)

    m_piv = df.groupby(["Month", "Year"])["Revenue"].sum().unstack() / 1e9
    months_lbl = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax = axes[0, 0]
    ax.plot(range(1, 13), m_piv[2023], marker="o", linewidth=2.5, color="#1f77b4", label="2023 Net Revenue")
    ax.plot(range(1, 13), m_piv[2024], marker="s", linewidth=2.5, color="#ff7f0e", linestyle="--", label="2024 Net Revenue")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(months_lbl)
    ax.set_title("Monthly Net Revenue Trend: 2023 vs. 2024 (in Billions)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Net Revenue (Billion)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True)

    rev_2023 = df[df["Year"] == 2023].groupby("Store_Location")["Revenue"].sum()
    rev_2024 = df[df["Year"] == 2024].groupby("Store_Location")["Revenue"].sum()
    store_ord = df.groupby("Store_Location")["Revenue"].sum().sort_values(ascending=True).index
    store_tot = df.groupby("Store_Location")["Revenue"].sum().loc[store_ord] / 1e9
    yoy_pct = ((rev_2024 - rev_2023) / rev_2023 * 100).loc[store_ord]

    ax = axes[0, 1]
    bars = ax.barh(store_ord, store_tot, color="#2b5c8f", alpha=0.88, height=0.6)
    ax.set_xlim(0, 6.1)
    ax.set_title("Total Net Revenue by Store Location & YoY Growth (%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Total Net Revenue (Billion)")
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    for bar, pct in zip(bars, yoy_pct):
        w = bar.get_width()
        col = "#1b7837" if pct > 0 else "#d73027"
        ax.text(w + 0.06, bar.get_y() + bar.get_height() / 2, f"{w:.2f}B ({pct:+.2f}% YoY)", va="center", fontsize=9.5, fontweight="bold", color=col)

    cat_rev = df.groupby("Product_Category")["Revenue"].sum().sort_values(ascending=False) / 1e9
    ax = axes[1, 0]
    colors_cat = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
    b_cat = ax.bar(cat_rev.index, cat_rev.values, color=colors_cat, width=0.55)
    ax.set_ylim(0, 9.5)
    ax.set_title("Net Revenue by Product Category (in Billions)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Net Revenue (Billion)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    for b in b_cat:
        h = b.get_height()
        pct = h / (total_rev / 1e9) * 100
        ax.text(b.get_x() + b.get_width() / 2, h + 0.15, f"{h:.2f}B\n({pct:.1f}%)", ha="center", fontsize=9.5, fontweight="bold")

    disc_df = df.groupby("Discount_Percentage").agg(Avg_Rev=("Revenue", "mean"), Avg_Units=("Units_Sold", "mean")).reset_index()
    ax = axes[1, 1]
    ax2 = ax.twinx()
    b_disc = ax.bar(disc_df["Discount_Percentage"].astype(str) + "%", disc_df["Avg_Rev"] / 1e3, color="#457b9d", alpha=0.8, width=0.45)
    ax2.plot(disc_df["Discount_Percentage"].astype(str) + "%", disc_df["Avg_Units"], color="#e63946", marker="D", linewidth=2.5)
    ax.set_ylim(0, 750)
    ax2.set_ylim(20, 30)
    ax.set_title("Discount Erosion: Avg Net Revenue vs. Units Sold per Txn", fontsize=12, fontweight="bold")
    ax.set_xlabel("Discount Percentage Tier")
    ax.set_ylabel("Avg Net Revenue per Txn (Thousands)", color="#457b9d", fontweight="bold")
    ax2.set_ylabel("Avg Units Sold per Txn", color="#e63946", fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    for b in b_disc:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 15, f"{h:.1f}k", ha="center", fontsize=9, fontweight="bold", color="#1d3557")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("eda_sales_trends.png", dpi=150)
    plt.close()
    print("    Saved Chart   : eda_sales_trends.png")

    # ---------------------------------------------------------
    # PHASE 2: STORE SEGMENTATION (K-MEANS CLUSTERING)
    # ---------------------------------------------------------
    rev_23_s = df[df["Year"] == 2023].groupby("Store_ID")["Revenue"].sum()
    rev_24_s = df[df["Year"] == 2024].groupby("Store_ID")["Revenue"].sum()
    yoy_store = ((rev_24_s - rev_23_s) / rev_23_s * 100).rename("YoY_Growth_%")

    store_kpis = df.groupby(["Store_ID", "Store_Location", "Region"]).agg(
        Total_Revenue=("Revenue", "sum"),
        Total_Units=("Units_Sold", "sum"),
        Txns=("Revenue", "count"),
        Avg_Txn_Rev=("Revenue", "mean"),
        Promo_Rate=("Promotion_Applied", lambda x: (x == "Yes").mean() * 100),
        Returning_Rate=("Customer_Type", lambda x: (x == "Returning").mean() * 100),
        Avg_Stock=("Stock_On_Hand", "mean"),
        Avg_Rating=("Store_Rating", "mean"),
    ).reset_index().merge(yoy_store, on="Store_ID")

    features = ["Total_Revenue", "Avg_Txn_Rev", "Total_Units", "Promo_Rate", "Returning_Rate", "Avg_Stock", "Avg_Rating", "YoY_Growth_%"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(store_kpis[features])

    km3 = KMeans(n_clusters=3, random_state=42, n_init=20)
    store_kpis["Cluster"] = km3.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, store_kpis["Cluster"])

    segment_map = {1: "Tier-1 Flagships", 0: "Promo & Loyalty Hubs", 2: "Developing Stores"}
    store_kpis["Segment"] = store_kpis["Cluster"].map(segment_map)
    store_kpis.sort_values("Total_Revenue", ascending=False).to_csv("store_segments.csv", index=False)

    print(f"\n[2] Store Segmentation Completed (K=3, Silhouette Score: {sil:.4f})")
    print(store_kpis[["Store_ID", "Store_Location", "Region", "Segment", "Total_Revenue", "YoY_Growth_%"]].to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), dpi=150)
    fig.suptitle("Phase 2: Unsupervised Store Segmentation (K-Means Clustering, K=3)", fontsize=15, fontweight="bold", y=0.98)

    ax = axes[0]
    palette = {"Tier-1 Flagships": "#1b7837", "Promo & Loyalty Hubs": "#2b5c8f", "Developing Stores": "#e66101"}
    for seg, grp in store_kpis.groupby("Segment"):
        ax.scatter(grp["Total_Revenue"] / 1e9, grp["Avg_Txn_Rev"] / 1e3, s=grp["Total_Units"] / 500, c=palette[seg], label=seg, alpha=0.85, edgecolors="black", linewidth=1.5)
        for _, row in grp.iterrows():
            ax.annotate(f"{row['Store_Location']}\n({row['Store_ID']})", (row["Total_Revenue"] / 1e9, row["Avg_Txn_Rev"] / 1e3), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9.5, fontweight="bold")

    ax.set_xlim(5.01, 5.26)
    ax.set_ylim(555, 576)
    ax.set_title("Store Segments: Total Net Revenue vs. Avg Transaction Value", fontsize=12, fontweight="bold")
    ax.set_xlabel("Total Net Revenue (Billion)")
    ax.set_ylabel("Average Transaction Revenue (Thousands)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(title="K-Means Store Segment", frameon=True, loc="lower right")

    cluster_z = pd.DataFrame(X_scaled, columns=["Total Rev", "Avg Ticket", "Units Sold", "Promo %", "Returning %", "Stock Depth", "Store Rating", "YoY Growth"])
    cluster_z["Segment"] = store_kpis["Segment"]
    cluster_z_mean = cluster_z.groupby("Segment").mean().loc[["Tier-1 Flagships", "Promo & Loyalty Hubs", "Developing Stores"]]

    ax = axes[1]
    sns.heatmap(cluster_z_mean.T, annot=True, fmt=".2f", cmap="RdYlBu_r", center=0, cbar_kws={"label": "Standardized Z-Score"}, ax=ax, linewidths=1)
    ax.set_title("Cluster Behavioral & Performance Fingerprint (Z-Scores)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Store Segment")
    ax.set_ylabel("Operational & Financial KPIs")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("store_segmentation.png", dpi=150)
    plt.close()
    print("    Saved Chart   : store_segmentation.png & store_segments.csv")

    # ---------------------------------------------------------
    # PHASE 3: TIME-SERIES REVENUE FORECASTING (H1 2025)
    # ---------------------------------------------------------
    m_ts = df.groupby(df["Date"].dt.to_period("M"))["Revenue"].sum().to_timestamp()
    m_ts.index.freq = "MS"
    m_df = m_ts.reset_index()
    m_df.columns = ["Date", "Revenue"]
    m_df["DaysInMonth"] = m_df["Date"].dt.days_in_month
    m_df["Daily_Rate"] = m_df["Revenue"] / m_df["DaysInMonth"]

    train_dr = m_df.iloc[:21].set_index("Date")["Daily_Rate"]
    train_dr.index.freq = "MS"
    test_rev = m_df.iloc[21:].set_index("Date")["Revenue"]
    test_days = m_df.iloc[21:].set_index("Date")["DaysInMonth"]

    hw_eval = ExponentialSmoothing(train_dr, trend="add", damped_trend=True, seasonal=None).fit()
    pred_hw_test = hw_eval.forecast(3) * test_days

    sarima_eval = SARIMAX(train_dr, order=(1, 0, 1), seasonal_order=(0, 1, 0, 12)).fit(disp=False)
    pred_sarima_test = sarima_eval.forecast(3) * test_days

    hw_mape = np.mean(np.abs((test_rev - pred_hw_test) / test_rev)) * 100
    sarima_mape = np.mean(np.abs((test_rev - pred_sarima_test) / test_rev)) * 100

    full_dr = m_df.set_index("Date")["Daily_Rate"]
    full_dr.index.freq = "MS"
    full_sarima = SARIMAX(full_dr, order=(1, 0, 1), seasonal_order=(0, 1, 0, 12)).fit(disp=False)
    full_hw = ExponentialSmoothing(full_dr, trend="add", damped_trend=True, seasonal=None).fit()

    future_dates = pd.date_range("2025-01-01", "2025-06-01", freq="MS")
    future_days = future_dates.days_in_month

    fc_res = full_sarima.get_forecast(6)
    fc_sarima_mean = fc_res.predicted_mean * future_days
    fc_ci = fc_res.conf_int()
    fc_lower = fc_ci.iloc[:, 0] * future_days
    fc_upper = fc_ci.iloc[:, 1] * future_days
    fc_hw_mean = full_hw.forecast(6) * future_days

    fc_out = pd.DataFrame({
        "Forecast_Month": future_dates.strftime("%Y-%m"),
        "Calendar_Days": future_days,
        "SARIMA_Calendar_Forecast": fc_sarima_mean.values.round(2),
        "Holt_Winters_Calendar_Forecast": fc_hw_mean.values.round(2),
        "SARIMA_Lower_95_CI": fc_lower.values.round(2),
        "SARIMA_Upper_95_CI": fc_upper.values.round(2),
    })
    fc_out.to_csv("h1_2025_forecast.csv", index=False)

    print(f"\n[3] Time-Series Forecasting Completed")
    print(f"    Holdout Test MAPE -> Holt-Winters: {hw_mape:.2f}% | SARIMA: {sarima_mape:.2f}%")
    print(fc_out.to_string(index=False))

    fig, ax = plt.subplots(figsize=(15, 6), dpi=150)
    ax.plot(m_df["Date"], m_df["Revenue"] / 1e9, marker="o", color="#1d3557", linewidth=2.5, label="Historical Net Revenue (2023–2024)")
    ax.plot(test_rev.index, pred_hw_test.values / 1e9, marker="^", color="#2a9d8f", linestyle="--", linewidth=2.2, label=f"Holt-Winters Test Fit (MAPE: {hw_mape:.2f}%)")
    ax.plot(future_dates, fc_sarima_mean.values / 1e9, marker="s", color="#e63946", linewidth=2.5, label="SARIMA Calendar Forecast (Jan–Jun 2025)")
    ax.plot(future_dates, fc_hw_mean.values / 1e9, marker="D", color="#f4a261", linestyle="-.", linewidth=2.2, label="Holt-Winters Calendar Forecast (Jan–Jun 2025)")
    ax.fill_between(future_dates, fc_lower.values / 1e9, fc_upper.values / 1e9, color="#e63946", alpha=0.18, label="95% Confidence Interval (SARIMA)")

    ax.axvline(pd.to_datetime("2024-09-15"), color="gray", linestyle=":", alpha=0.8, label="Train / Test Split (Oct 2024)")
    ax.axvline(pd.to_datetime("2024-12-15"), color="#1d3557", linestyle="--", alpha=0.8, label="Forecast Horizon Start (Jan 2025)")
    ax.set_title("Phase 3: Multi-Model Time-Series Revenue Forecasting (Historical 2023–2024 & H1 2025 Projection)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Timeline (Month)")
    ax.set_ylabel("Monthly Net Revenue (Billion)")
    ax.set_ylim(1.40, 1.95)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=9.5)

    plt.tight_layout()
    plt.savefig("revenue_forecasting.png", dpi=150)
    plt.close()
    print("    Saved Chart   : revenue_forecasting.png & h1_2025_forecast.csv")
    print("=" * 70)


if __name__ == "__main__":
    main()