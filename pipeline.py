"""End-to-end Customer Segmentation batch pipeline:
1. Load (or generate) raw e-commerce transactions.
2. Clean & validate data with Pandas (missing values, duplicates, cancellations, outliers).
3. Compute RFM metrics & treat RFM skewness/outliers.
4. Scale features (log1p + StandardScaler) and run K-Means with Elbow & Silhouette validation.
5. Export analytical outputs, Power BI star-schema CSVs, and EDA/cluster figures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import pandas as pd

from src.cleaning import clean_transactions
from src.clustering import fit_kmeans_rfm
from src.eda import generate_eda_and_cluster_figures
from src.generate_dataset import generate_ecommerce_dataset
from src.rfm import compute_rfm, treat_rfm_outliers


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _write_markdown_report(
    profiles_df: pd.DataFrame,
    cleaning_report: dict[str, Any],
    rfm_outlier_stats: dict[str, Any],
    metrics: dict[str, Any],
    output_path: Path,
) -> None:
    lines = [
        "# Customer Segmentation Profiles & Business Recommendations",
        "",
        "## 1. Data Cleaning Summary",
        f"- **Initial raw rows**: {cleaning_report['initial_rows']:,}",
        f"- **Cleaned valid rows**: {cleaning_report['final_rows']:,} ({cleaning_report['retention_rate_pct']}% retained)",
        f"- **Missing `CustomerID` removed**: {cleaning_report['missing_customer_id_removed']:,}",
        f"- **Cancelled / non-positive quantity rows removed**: {cleaning_report['cancelled_or_nonpositive_qty_removed']:,}",
        f"- **Zero/negative `UnitPrice` removed**: {cleaning_report['nonpositive_unit_price_removed']:,}",
        f"- **Duplicate rows removed**: {cleaning_report['duplicate_rows_removed']:,}",
        f"- **Transaction outliers capped (99th pct)**: {cleaning_report['outliers_capped_quantity']} quantity, {cleaning_report['outliers_capped_unit_price']} unit price",
        "",
        "## 2. RFM Outlier Treatment & Clustering Validation",
        f"- **Selected Clusters (`k`)**: {metrics['optimal_k']}",
        f"- **Silhouette Score**: {metrics['silhouette_score']}",
        f"- **Inertia (WCSS)**: {metrics['inertia']:,}",
        f"- **RFM Skewness (Before → After 99th-pct Cap)**: "
        + ", ".join(
            f"{m}: {rfm_outlier_stats['skew_before'][m]} → {rfm_outlier_stats['skew_after'][m]}"
            for m in ["Recency", "Frequency", "Monetary"]
        ),
        "",
        "## 3. Customer Segment Profiles",
        "",
        "| Segment | Customers | Share (%) | Total Revenue ($) | Revenue Share (%) | Avg Recency (d) | Avg Frequency | Avg Monetary ($) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for _, row in profiles_df.iterrows():
        lines.append(
            f"| {row['Segment']} | {int(row['CustomerCount']):,} | {row['CustomerSharePct']}% | "
            f"${row['TotalRevenue']:,.2f} | {row['RevenueSharePct']}% | {row['AvgRecencyDays']} | "
            f"{row['AvgFrequency']} | ${row['AvgMonetary']:,.2f} |"
        )

    lines.extend(["", "## 4. Actionable Business Recommendations", ""])
    for _, row in profiles_df.iterrows():
        lines.extend(
            [
                f"### {row['Segment']} ({row['CustomerSharePct']}% of customers, {row['RevenueSharePct']}% of revenue)",
                f"- **Profile**: {row['PersonaDescription']}",
                f"- **Primary Goal**: {row['BusinessGoal']}",
                f"- **Recommended Action**: {row['RecommendedAction']}",
                f"- **Preferred Channel**: {row['PreferredChannel']}",
                "",
            ]
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(
    raw_csv_path: str | Path | None = None,
    project_root: str | Path | None = None,
    n_clusters: int | None = None,
) -> dict[str, Any]:
    """Execute the full segmentation pipeline and persist artifacts."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    raw_path = (
        Path(raw_csv_path)
        if raw_csv_path is not None
        else root / "data" / "ecommerce_transactions.csv"
    )
    if not raw_path.exists():
        generate_ecommerce_dataset(raw_path)

    raw_df = pd.read_csv(raw_path)
    clean_tx, cleaning_report = clean_transactions(raw_df)
    rfm_df = compute_rfm(clean_tx)
    rfm_treated, rfm_outlier_stats = treat_rfm_outliers(rfm_df)
    clustering_out = fit_kmeans_rfm(rfm_treated, n_clusters=n_clusters)

    segmented_df: pd.DataFrame = clustering_out["segmented_df"]
    profiles_df: pd.DataFrame = clustering_out["profiles_df"]
    eval_df: pd.DataFrame = clustering_out["eval_df"]
    metrics: dict[str, Any] = clustering_out["metrics"]

    # Persist flat data & reports outputs (no nested subfolders)
    data_dir = root / "data"
    reports_dir = root / "reports"
    for d in [data_dir, reports_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Power BI Star Schema tables
    dim_cols = [
        "CustomerID",
        "Country",
        "PreferredCategory",
        "PreferredChannel",
        "FirstPurchase",
        "LastPurchase",
        "TenureDays",
        "Recency_Raw",
        "Frequency_Raw",
        "Monetary_Raw",
        "AvgOrderValue",
        "TotalItems",
        "R_Score",
        "F_Score",
        "M_Score",
        "RFM_Score",
        "RFM_Code",
        "Cluster",
        "Segment",
        "IsRFMOutlier",
    ]
    dim_customers = segmented_df[dim_cols].rename(
        columns={
            "Recency_Raw": "RecencyDays",
            "Frequency_Raw": "OrderCount",
            "Monetary_Raw": "LifetimeSpend",
        }
    )
    dim_customers.to_csv(data_dir / "dim_customers_rfm.csv", index=False)

    fact_cols = [
        "InvoiceNo",
        "InvoiceDate",
        "CustomerID",
        "Country",
        "Category",
        "Channel",
        "Quantity",
        "UnitPrice",
        "TotalAmount",
        "IsQuantityOutlier",
        "IsPriceOutlier",
    ]
    clean_tx[fact_cols].to_csv(data_dir / "fact_transactions_clean.csv", index=False)
    profiles_df.to_csv(data_dir / "segment_summary.csv", index=False)

    # Save reports & figures directly in reports/
    (reports_dir / "cleaning_report.json").write_text(
        json.dumps(cleaning_report, indent=2), encoding="utf-8"
    )
    model_summary = {
        **metrics,
        "rfm_outlier_treatment": rfm_outlier_stats,
    }
    (reports_dir / "model_metrics.json").write_text(
        json.dumps(model_summary, indent=2), encoding="utf-8"
    )
    _write_markdown_report(
        profiles_df,
        cleaning_report,
        rfm_outlier_stats,
        metrics,
        reports_dir / "segment_profiles.md",
    )

    figure_paths = generate_eda_and_cluster_figures(
        clean_tx, segmented_df, profiles_df, eval_df, reports_dir
    )

    return {
        "cleaning_report": cleaning_report,
        "rfm_outlier_stats": rfm_outlier_stats,
        "metrics": metrics,
        "profiles": profiles_df.to_dict(orient="records"),
        "figures": [str(p) for p in figure_paths],
    }


if __name__ == "__main__":
    summary = run_pipeline()
    print("Pipeline completed successfully!")
    print(f"Cleaned rows: {summary['cleaning_report']['final_rows']:,} / {summary['cleaning_report']['initial_rows']:,}")
    print(f"Optimal k: {summary['metrics']['optimal_k']} | Silhouette: {summary['metrics']['silhouette_score']}")
    for p in summary["profiles"]:
        print(
            f"  - {p['Segment']}: {p['CustomerCount']} customers ({p['CustomerSharePct']}%), "
            f"Revenue ${p['TotalRevenue']:,.2f} ({p['RevenueSharePct']}%)"
        )
