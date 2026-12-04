"""Exploratory Data Analysis (EDA) and clustering visualization generator."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="notebook")
SEGMENT_PALETTE = {
    "Champions": "#10b981",
    "Loyal Customers": "#3b82f6",
    "Potential Loyalists": "#f59e0b",
    "At Risk / Hibernating": "#ef4444",
}


def generate_eda_and_cluster_figures(
    clean_tx: pd.DataFrame,
    segmented_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    output_dir: str | Path,
) -> list[Path]:
    """Create and save publication-ready EDA, Elbow/Silhouette, and cluster figures."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1. Monthly Revenue & Order Volume Trend
    tx = clean_tx.copy()
    tx["YearMonth"] = tx["InvoiceDate"].dt.to_period("M").astype(str)
    monthly = tx.groupby("YearMonth", as_index=False).agg(
        Revenue=("TotalAmount", "sum"),
        Orders=("InvoiceNo", "nunique"),
        ActiveCustomers=("CustomerID", "nunique"),
    )

    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.bar(monthly["YearMonth"], monthly["Revenue"], color="#3b82f6", alpha=0.8, label="Revenue ($)")
    ax1.set_ylabel("Monthly Revenue ($)", color="#1d4ed8", fontweight="bold")
    ax1.tick_params(axis="x", rotation=45)

    ax2 = ax1.twinx()
    ax2.plot(monthly["YearMonth"], monthly["Orders"], color="#ef4444", marker="o", linewidth=2.2, label="Orders")
    ax2.set_ylabel("Unique Orders", color="#b91c1c", fontweight="bold")
    plt.title("Monthly Revenue & Order Volume Trend (Cleaned Transactions)", fontweight="bold", pad=14)
    fig.tight_layout()
    p1 = out / "01_monthly_revenue_trend.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. RFM Distributions: Raw vs Log-Transformed (Outlier & Skewness Treatment)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for i, col in enumerate(["Recency", "Frequency", "Monetary"]):
        raw_col = f"{col}_Raw" if f"{col}_Raw" in segmented_df.columns else col
        sns.histplot(segmented_df[raw_col], bins=30, kde=True, ax=axes[0, i], color="#6366f1")
        axes[0, i].set_title(f"{col} (Raw, skew={segmented_df[raw_col].skew():.2f})")

        sns.histplot(np.log1p(segmented_df[col]), bins=30, kde=True, ax=axes[1, i], color="#10b981")
        axes[1, i].set_title(f"log1p({col}) After Capping (skew={np.log1p(segmented_df[col]).skew():.2f})")
    plt.suptitle("RFM Feature Distributions: Raw vs. Outlier-Treated & Log-Transformed", fontweight="bold", y=1.02)
    fig.tight_layout()
    p2 = out / "02_rfm_distributions_before_after.png"
    fig.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. EDA Correlations & Revenue by Category
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    corr_cols = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "TenureDays"]
    corr = segmented_df[corr_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[0], square=True)
    axes[0].set_title("Customer Behavioral Correlation Matrix", fontweight="bold")

    cat_rev = tx.groupby("Category", as_index=False)["TotalAmount"].sum().sort_values("TotalAmount", ascending=True)
    axes[1].barh(cat_rev["Category"], cat_rev["TotalAmount"], color="#0ea5e9")
    axes[1].set_xlabel("Total Revenue ($)")
    axes[1].set_title("Revenue Contribution by Product Category", fontweight="bold")
    fig.tight_layout()
    p3 = out / "03_eda_correlations_and_categories.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Elbow Method & Silhouette Score (k = 2..10)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(eval_df["k"], eval_df["inertia"], marker="o", linewidth=2.2, color="#2563eb")
    axes[0].set_title("Elbow Method (Inertia vs. k)", fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    axes[0].set_xticks(eval_df["k"])

    best_k = int(profiles_df["Cluster"].nunique())
    axes[1].plot(eval_df["k"], eval_df["silhouette_score"], marker="s", linewidth=2.2, color="#10b981")
    axes[1].axvline(best_k, color="#ef4444", linestyle="--", label=f"Selected k = {best_k}")
    axes[1].set_title("Silhouette Score vs. k", fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(eval_df["k"])
    axes[1].legend()
    fig.tight_layout()
    p4 = out / "04_elbow_and_silhouette.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Segment Profiles Comparison (Customer Share vs Revenue Share + PCA Scatter)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(profiles_df))
    width = 0.36
    axes[0].bar(x - width / 2, profiles_df["CustomerSharePct"], width, label="Customers (%)", color="#60a5fa")
    axes[0].bar(x + width / 2, profiles_df["RevenueSharePct"], width, label="Revenue (%)", color="#10b981")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(profiles_df["Segment"], rotation=18, ha="right")
    axes[0].set_ylabel("Percentage Share (%)")
    axes[0].set_title("Customer Share vs. Revenue Share by Segment", fontweight="bold")
    axes[0].legend()

    for seg, grp in segmented_df.groupby("Segment"):
        axes[1].scatter(
            grp["PCA_1"],
            grp["PCA_2"],
            s=32,
            alpha=0.72,
            label=seg,
            color=SEGMENT_PALETTE.get(seg, "#8b5cf6"),
        )
    axes[1].set_title("K-Means Customer Segments (2D PCA Projection)", fontweight="bold")
    axes[1].set_xlabel("PCA Component 1 (Spend & Frequency Axis)")
    axes[1].set_ylabel("PCA Component 2 (Recency Axis)")
    axes[1].legend(frameon=True)
    fig.tight_layout()
    p5 = out / "05_cluster_profiles_comparison.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths
