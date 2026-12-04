# Power BI Dashboard Setup Guide

Use the pre-cleaned, star-schema exports in `data/` to build the interactive Power BI report in Power BI Desktop.

## 1. Data Sources to Import
Import these three CSV files via **Get Data → Text/CSV**:
1. `data/fact_transactions_clean.csv` — Transaction line-item fact table
2. `data/dim_customers_rfm.csv` — Customer dimension with RFM metrics, scores, and K-Means segment labels
3. `data/segment_summary.csv` — Aggregated segment profiles and recommended business actions

## 2. Data Model & Relationships
Create the following relationships in **Model View**:

```mermaid
erDiagram
    dim_customers_rfm ||--o{ fact_transactions_clean : "CustomerID (1:Many)"
    segment_summary ||--o{ dim_customers_rfm : "Segment (1:Many)"
```

- `dim_customers_rfm[CustomerID]` (1) → `fact_transactions_clean[CustomerID]` (*) — Single cross-filter direction
- `segment_summary[Segment]` (1) → `dim_customers_rfm[Segment]` (*) — Single cross-filter direction

## 3. Add Measures
Create a dedicated `_Measures` table (via **Enter Data**) and copy-paste the measures from `powerbi/DAX_Measures.dax`.

## 4. Recommended Report Pages & Visuals

### Page 1: Executive Customer Segmentation Overview
- **KPI Cards (Top Row)**: `Total Customers`, `Total Revenue`, `Average Order Value`, `Repeat Purchase Rate %`, `At-Risk Revenue Exposure`
- **Donut Chart**: Customer Share % by `Segment`
- **Clustered Bar Chart**: `Total Revenue` vs `Total Customers` by `Segment`
- **Scatter Plot**: `Avg Recency (Days)` (X-axis) vs `Avg Customer Lifetime Value` (Y-axis), Bubble Size = `Avg Purchase Frequency`, Legend = `Segment`
- **Line & Clustered Column Chart**: Monthly `Total Revenue` and `Total Orders` over `InvoiceDate`
- **Slicers**: `Segment`, `Country`, `Category`, `Channel`, `InvoiceDate` (Between)

### Page 2: Segment Profiles & Retention Playbook
- **Matrix / Table**: `Segment`, `Total Customers`, `Customer Share %`, `Total Revenue`, `Revenue Share %`, `Avg Recency (Days)`, `Avg Purchase Frequency`, `Avg Customer Lifetime Value`, `RecommendedAction`
- **Stacked Bar Chart**: `Total Revenue` by `PreferredCategory` and `Segment`
- **Stacked Column Chart**: `Total Customers` by `PreferredChannel` and `Segment`
