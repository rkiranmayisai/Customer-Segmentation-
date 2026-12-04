# Customer Segmentation Intelligence (RFM + K-Means + Power BI + FastAPI)

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Data-Pandas_%26_NumPy-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Power BI](https://img.shields.io/badge/BI-Power_BI_Ready-F2C811?style=for-the-badge&logo=powerbi&logoColor=black)

An end-to-end **Data Analytics & Machine Learning** customer segmentation solution that transforms raw, messy e-commerce transaction logs into actionable customer personas, Power BI star-schema datasets, and an interactive FastAPI analytics dashboard.

---

## 1. Business Problem & Objectives
Uniform marketing campaigns waste budget on already-loyal buyers while failing to intervene early when high-potential customers begin churning. This project builds a reproducible segmentation workflow to:
1. Audit, clean, and validate raw transaction records using **Pandas**.
2. Engineer **RFM (Recency, Frequency, Monetary)** customer behavioral features and treat extreme outliers.
3. Determine the optimal number of segments scientifically using the **Elbow Method** and **Silhouette Score**.
4. Translate K-Means clusters into **business personas and targeted retention/growth playbooks**.
5. Export clean **Power BI** star-schema tables with **DAX measures**, alongside a live **FastAPI** web dashboard.

---

## 2. Analytical Workflow

```
Raw Transactions CSV (11,793 rows)
        │
        ▼
[1] Pandas Data Cleaning & Validation (src/cleaning.py)
    • Remove missing CustomerID (295), cancelled orders (295), invalid UnitPrice (58), duplicates (164)
    • Normalize text casing & whitespace; flag & cap 99th-percentile transaction outliers
        │
        ▼
[2] Exploratory Data Analysis & RFM Engineering (src/rfm.py, src/eda.py)
    • Aggregate 10,981 clean line items → 1,198 unique customers (5,639 orders)
    • Compute Recency, Frequency, Monetary, AvgOrderValue, TenureDays, 1–5 RFM Quintiles
        │
        ▼
[3] Outlier Treatment, Log Transform & Feature Scaling (src/clustering.py)
    • Winsorize extreme RFM right-tail (99th percentile), apply log1p + StandardScaler
        │
        ▼
[4] K-Means Evaluation & Clustering
    • Evaluate k = 2..10 → Optimal k = 4 (Silhouette = 0.496, Inertia = 618.43)
        │
        ├──► Power BI Star Schema + DAX (data/, powerbi/)
        ├──► Analytical Reports & Figures (reports/, notebooks/)
        └──► Interactive FastAPI Dashboard (main.py, index.html, script.js)
```

---

## 3. Dataset & Data Cleaning Log
The primary dataset (`data/ecommerce_transactions.csv`) is a reproducible synthetic e-commerce transaction log (generated via `src/generate_dataset.py`, `seed=42`) modeled after retail invoice logs with realistic data-quality anomalies for cleaning validation. The web dashboard also supports legacy Telco subscription CSVs (`sample_customers.csv`).

| Cleaning & Outlier Step | Count / Metric |
|---|---:|
| Initial raw rows | 11,793 |
| Missing `CustomerID` removed | 295 |
| Cancelled / non-positive quantity rows removed | 295 |
| Zero or negative `UnitPrice` removed | 58 |
| Exact duplicate rows removed | 164 |
| **Final cleaned rows retained** | **10,981 (93.11%)** |
| Quantity outliers capped at 99th percentile (`7.0`) | 34 rows |
| UnitPrice outliers capped at 99th percentile (`$280.93`) | 110 rows |
| Total Revenue (Raw → Cleaned) | `$3,771,511.26` → `$3,199,594.33` |

---

## 4. Exploratory Data Analysis (EDA) & Outlier Treatment
- **RFM Right-Skewness Reduction**: Transaction-level and customer-level 99th-percentile capping plus `log1p` transformation reduced skewness before clustering so high-spend outliers do not distort Euclidean centroids.
- **Generated EDA Visuals** (stored in `reports/`):
  - `01_monthly_revenue_trend.png` — Monthly revenue & unique order volume across 2025
  - `02_rfm_distributions_before_after.png` — Raw vs. capped + `log1p` RFM distributions
  - `03_eda_correlations_and_categories.png` — Behavioral correlation matrix & revenue by product category

![EDA Monthly Revenue Trend](reports/01_monthly_revenue_trend.png)
![RFM Distributions Before and After](reports/02_rfm_distributions_before_after.png)

---

## 5. K-Means Validation: Elbow Method & Silhouette Score
Using `log1p`-transformed and `StandardScaler`-normalized `[Recency, Frequency, Monetary]`, K-Means was evaluated across `k = 2..10`:

| `k` | Inertia (WCSS) | Silhouette Score | Calinski-Harabasz |
|---:|---:|---:|---:|
| 2 | 1,595.27 | 0.4670 | 1,498.49 |
| 3 | 1,035.34 | 0.4414 | 1,476.63 |
| **4** | **618.43** | **0.4960** | **1,914.99** |
| 5 | 545.82 | 0.4560 | 1,665.60 |
| 6 | 473.47 | 0.4112 | 1,571.24 |

**Why `k = 4`?** Both the **Elbow inflection** (sharp drop from `1,595.27 → 618.43`, followed by diminishing returns) and the **peak Silhouette Score (`0.4960`)** and **Calinski-Harabasz Index (`1,914.99`)** independently confirm 4 well-separated clusters.

![Elbow and Silhouette Evaluation](reports/04_elbow_and_silhouette.png)

---

## 6. Customer Segment Profiles & Business Recommendations

| Segment | Customers | Customer Share | Total Revenue | Revenue Share | Avg Recency | Avg Frequency | Avg Spend |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Champions** | 247 | 20.62% | $2,129,192.16 | **66.55%** | 16.28 days | 10.88 | $8,620.21 |
| **Loyal Customers** | 376 | 31.39% | $832,919.26 | **26.03%** | 54.91 days | 5.26 | $2,215.21 |
| **Potential Loyalists** | 261 | 21.79% | $140,631.45 | **4.40%** | 26.54 days | 1.93 | $538.82 |
| **At Risk / Hibernating** | 314 | 26.21% | $96,851.46 | **3.03%** | 236.08 days | 1.49 | $308.44 |

### Key Strategic Takeaways
1. **Protect Revenue Concentration**: **Champions** represent just **20.62%** of customers yet generate **66.55%** of total revenue (`$2.13M`). Prioritize VIP retention, early product access, and referral incentives over margin-eroding discounts.
2. **Grow Mid-Tier Basket Size**: **Loyal Customers** (**31.39%** of users, **26.03%** of revenue) buy consistently (`5.26` orders on average). Bundle cross-sells and loyalty point milestones to graduate them into Champions.
3. **Convert Recent Buyers Early**: **Potential Loyalists** purchased recently (`26.54` days avg recency) but have low repeat frequency (`1.93`). Trigger a 14-day onboarding sequence and second-order voucher.
4. **Automate Low-Cost Win-Back**: **At Risk / Hibernating** customers (`236.08` days avg recency) contribute only **3.03%** of revenue; use automated win-back email/SMS flows and exit surveys rather than high-cost paid retargeting.

![Cluster Profiles Comparison](reports/05_cluster_profiles_comparison.png)

---

## 7. Power BI Integration
Cleaned star-schema tables and DAX measures are ready to load directly into Power BI Desktop:
- **Tables** (`data/`):
  - `dim_customers_rfm.csv` (1,198 customer profiles with R/F/M scores, cluster IDs, and segment personas)
  - `fact_transactions_clean.csv` (10,981 cleaned transaction line items)
  - `segment_summary.csv` (segment KPIs & business recommendations)
- **DAX Measures**: [`powerbi/DAX_Measures.dax`](powerbi/DAX_Measures.dax)
- **Setup & Visual Guide**: [`powerbi/POWER_BI_SETUP_GUIDE.md`](powerbi/POWER_BI_SETUP_GUIDE.md)

---

## 8. Project Structure

```text
Customer-Segmentation-/
├── data/
│   ├── ecommerce_transactions.csv
│   ├── dim_customers_rfm.csv
│   ├── fact_transactions_clean.csv
│   └── segment_summary.csv
├── notebooks/
│   └── customer_segmentation_analysis.ipynb
├── powerbi/
│   ├── DAX_Measures.dax
│   └── POWER_BI_SETUP_GUIDE.md
├── reports/
│   ├── cleaning_report.json
│   ├── model_metrics.json
│   ├── segment_profiles.md
│   ├── 01_monthly_revenue_trend.png
│   ├── 02_rfm_distributions_before_after.png
│   ├── 03_eda_correlations_and_categories.png
│   ├── 04_elbow_and_silhouette.png
│   └── 05_cluster_profiles_comparison.png
├── src/
│   ├── generate_dataset.py
│   ├── cleaning.py
│   ├── rfm.py
│   ├── clustering.py
│   ├── eda.py
│   └── pipeline.py
├── tests/
│   └── test_pipeline.py
├── main.py
├── index.html
├── script.js
├── style.css
├── sample_customers.csv
└── requirements.txt
```

---

## 9. Getting Started

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/rkiranmayisai/Customer-Segmentation-.git
cd Customer-Segmentation-
pip install -r requirements.txt
```

### 2. Run the Full Data Science Pipeline
Rebuilds cleaned datasets, Power BI exports, JSON/Markdown reports, and all 5 EDA/clustering figures:
```bash
python -m src.pipeline
```

### 3. Run the Interactive FastAPI Dashboard
```bash
python main.py
```
Open `http://localhost:8000` in your browser, click **Load E-Commerce RFM Demo** (or upload your own transaction/Telco CSV), inspect Elbow & Silhouette charts, explore live `Audiences` and `Campaigns`, and download the segmented CSV.

### 4. Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

---

## License
MIT License
