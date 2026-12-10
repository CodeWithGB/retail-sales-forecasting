# Retail Analytics & AI-Powered Sales Forecasting System

An end-to-end **Retail Sales Analytics, Store Segmentation, and Time-Series Forecasting System** built as a data-driven decision-support tool for a national retail chain. This capstone project analyzes **73,000 transaction records** spanning **January 2023 – December 2024** across **8 store locations**, **4 geographic regions**, **5 product categories**, and **20 national brands**.

---

## Project Objectives
1. **Exploratory Data Analysis & Growth Drivers:** Audit data quality and analyze sales across stores, categories, brands, customer types, and discount tiers to uncover seasonal trends and revenue patterns.
2. **Unsupervised Store Segmentation:** Segment retail locations using **K-Means Clustering (`K = 3`)** across 8 standardized financial and operational KPIs.
3. **Time-Series Revenue Forecasting:** Build and evaluate **Calendar-Adjusted Holt-Winters** and **SARIMA** models to project H1 2025 monthly revenue with 95% confidence intervals.
4. **Interactive AI Dashboard:** Deliver real-time executive filtering, store clustering, dynamic revenue forecasting, and a discount margin recovery simulator via **Streamlit** and **Plotly**.

---

## Dataset Overview
* **File:** `Retail_Sales_Data_Unlox.csv`
* **Timeframe:** January 1, 2023 – December 31, 2024 (731 consecutive days)
* **Dimensions:** 73,000 rows × 19 columns (`0` missing values, `0` duplicate records)
* **Accounting Integrity:** Verified exact consistency across all records:
  * `Total_Sales = Unit_Price × Units_Sold`
  * `Revenue = Total_Sales × (1 − Discount_Percentage / 100)`

### Financial Baseline (2023–2024)
| Metric | Value |
| :--- | :--- |
| **Cumulative Gross Sales** | ₹45,708,091,467.57 (₹45.71B) |
| **Cumulative Promotional Discounts** | ₹4,574,308,602.82 (₹4.57B) |
| **Cumulative Net Revenue** | ₹41,133,782,864.75 (₹41.13B) |
| **Total Units Sold** | 1,817,305 units (Avg 24.89 units/order) |
| **Average Transaction Revenue** | ₹563,476.48 (Median: ₹422,356.45) |
| **Average Store Rating** | 4.25 / 5.00 |

---

## Key Analytical Findings

### 1. Exploratory Data Analysis & Revenue Drivers
* **Category Diversification:** Revenue is balanced across all five categories—**Electronics** (₹8.32B, 20.22%), **Home Appliances** (₹8.26B, 20.09%), **Fashion** (₹8.22B, 19.97%), **Groceries** (₹8.17B, 19.86%), and **Sports** (₹8.17B, 19.85%). Top subcategories are **Laptops** (₹2.81B), **Footwear** (₹2.79B), and **Cleaning** (₹2.78B).
* **Regional & Customer Mix:** **West** (37.46%) and **South** (37.42%) lead regional turnover with 3 stores each. **Returning customers** generate 59.90% of net revenue (₹24.64B) vs. 40.10% from **New customers** (₹16.49B).
* **Calendar-Day Seasonality:** Monthly revenue correlates strongly with calendar days per month (`r = 0.8343`), dipping every February and peaking in 31-day months (March, May, July, August, October, December). Overall YoY revenue shifted marginally by `-0.72%` (₹20.64B in 2023 vs. ₹20.49B in 2024).
* **Discount Margin Erosion:** Average order quantity stays flat (~24.9 units/order) across all discount tiers (`0%` to `20%`), meaning 20% discounts reduce average net ticket value from ₹627,932 to ₹498,737 (`-20.57%`) without lifting unit volume.

### 2. Unsupervised Store Segmentation (K-Means, `K = 3`)
Standardized Z-score clustering (Silhouette Score: `0.2903`) categorized the 8 stores into three operational tiers:

| Segment | Stores | Operational Profile |
| :--- | :--- | :--- |
| **Tier-1 Flagships** | Delhi (`STR_103`), Bangalore (`STR_102`), Mumbai (`STR_101`), Chennai (`STR_104`) | Highest total revenue (₹5.17B–₹5.22B), highest avg ticket (₹567k), deepest stock, lowest promo dependency. Bangalore leads YoY growth (`+3.66%`). |
| **Promo & Loyalty Hubs** | Pune (`STR_105`), Kolkata (`STR_107`) | Highest returning customer share (`60.46%`) and promotion rate (`30.34%`), high unit volume, lower average ticket value (₹558k). |
| **Developing Stores** | Ahmedabad (`STR_108`), Hyderabad (`STR_106`) | Lowest unit throughput, lowest average stock depth, and slight YoY revenue contraction (`-0.25%` and `-1.54%`). |

### 3. Time-Series Revenue Forecasting (H1 2025)
Models were trained on **Jan 2023 – Sep 2024** (21 months) and tested on **Oct – Dec 2024** (3-month holdout):

| Model | Holdout MAE | Holdout RMSE | Holdout MAPE | H1 2025 Projected Revenue |
| :--- | :---: | :---: | :---: | :---: |
| **Calendar-Adjusted Holt-Winters (Damped Trend)** | ₹24.10M | ₹26.91M | **1.40%** | **₹10.13B** |
| **Calendar-Adjusted SARIMA(1,0,1)(0,1,0,12)** | ₹42.99M | ₹54.28M | **2.50%** | **₹10.16B** (95% CI: ₹9.67B–₹10.65B) |
| **Unadjusted Direct SARIMA(1,0,0)(0,1,0,12)** | ₹42.95M | ₹54.37M | **2.49%** | Benchmark |

### 4. Strategic Recommendations
* **Cap Unconditional Discounts at 10%:** Eliminating 15% and 20% flat markdowns recovers **₹1.37B (+3.33%)** in net margin without sacrificing unit demand.
* **Introduce Minimum-Spend Bundles in Promo Hubs:** Transition Pune and Kolkata from blanket discounts to spend-threshold offers to raise basket value toward Tier-1 Flagship levels.
* **Align Inventory to Calendar Cycles:** Scale down February 2025 procurement by ~9.5% relative to January before ramping stock for the March 2025 peak (₹1.80B projected).

---

## Project Repository Structure

```text
Retail_Analytics_Project/
├── Retail_Sales_Data_Unlox.csv                 # Raw dataset (73,000 records)
├── analysis_and_modeling.py                    # Batch EDA, K-Means & Forecasting pipeline
├── app.py                                      # Interactive 4-tab Streamlit AI Dashboard
├── requirements.txt                            # Python library dependencies
├── Retail_Analytics_Capstone_Project_Report.docx  # Full executive Word report with charts
├── eda_sales_trends.png                        # Phase 1 visual chart
├── store_segmentation.png                      # Phase 2 K-Means cluster visual
├── revenue_forecasting.png                     # Phase 3 H1 2025 forecast visual
└── README.md                                   # Project documentation
```

---

## Tech Stack
* **Language:** Python 3.9+
* **Data Manipulation:** `pandas`, `numpy`
* **Machine Learning & Time-Series:** `scikit-learn` (K-Means, StandardScaler), `statsmodels` (SARIMAX,
