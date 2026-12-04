"""RFM (Recency, Frequency, Monetary) feature engineering and outlier treatment."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def _safe_mode(series: pd.Series, default: str = "Unknown") -> str:
    mode_vals = series.mode()
    return str(mode_vals.iloc[0]) if len(mode_vals) > 0 else default


def _safe_quintile(series: pd.Series, ascending_better: bool = True) -> pd.Series:
    """Assign 1-5 quintile scores safely even for small customer counts."""
    n = len(series)
    if n <= 1:
        return pd.Series([3] * n, index=series.index, dtype=int)
    q = min(5, n)
    labels = list(range(1, q + 1)) if ascending_better else list(range(q, 0, -1))
    return pd.qcut(series.rank(method="first"), q=q, labels=labels).astype(int)


def compute_rfm(
    clean_df: pd.DataFrame,
    snapshot_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Aggregate cleaned transactions into customer-level RFM & behavioral metrics.

    - Recency: days since the customer's most recent purchase (relative to snapshot_date).
    - Frequency: count of distinct invoices per customer.
    - Monetary: total spend (TotalAmount) per customer.
    """
    if clean_df.empty:
        raise ValueError("Cannot compute RFM on an empty transaction dataset.")

    df = clean_df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["InvoiceDate"]):
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    if snapshot_date is None:
        snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("CustomerID", as_index=False)
        .agg(
            Recency=("InvoiceDate", lambda s: int((snapshot_date - s.max()).days)),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalAmount", "sum"),
            TotalItems=("Quantity", "sum"),
            FirstPurchase=("InvoiceDate", "min"),
            LastPurchase=("InvoiceDate", "max"),
            Country=("Country", lambda s: _safe_mode(s, "Unknown")),
            PreferredCategory=("Category", lambda s: _safe_mode(s, "General")),
            PreferredChannel=("Channel", lambda s: _safe_mode(s, "Web")),
        )
    )

    rfm["Monetary"] = rfm["Monetary"].round(2)
    rfm["AvgOrderValue"] = (rfm["Monetary"] / rfm["Frequency"]).round(2)
    rfm["TenureDays"] = (rfm["LastPurchase"] - rfm["FirstPurchase"]).dt.days + 1

    # Classic 1-5 quintile RFM scores (R is inverted: lower days = score 5)
    rfm["R_Score"] = _safe_quintile(rfm["Recency"], ascending_better=False)
    rfm["F_Score"] = _safe_quintile(rfm["Frequency"], ascending_better=True)
    rfm["M_Score"] = _safe_quintile(rfm["Monetary"], ascending_better=True)
    rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
    rfm["RFM_Code"] = (
        rfm["R_Score"].astype(str) + rfm["F_Score"].astype(str) + rfm["M_Score"].astype(str)
    )

    return rfm


def treat_rfm_outliers(
    rfm_df: pd.DataFrame,
    upper_quantile: float = 0.99,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Flag IQR outliers and cap extreme right-tail values on RFM features for
    stable K-Means clustering while preserving original raw columns.
    """
    df = rfm_df.copy()
    metrics = ["Recency", "Frequency", "Monetary"]
    stats: dict[str, Any] = {"skew_before": {}, "skew_after": {}, "iqr_outliers": {}}

    for col in metrics:
        df[f"{col}_Raw"] = df[col]
        stats["skew_before"][col] = round(float(df[col].skew()), 3)

        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        upper_fence = q3 + 1.5 * iqr
        stats["iqr_outliers"][col] = int((df[col] > upper_fence).sum())

        cap_val = float(df[col].quantile(upper_quantile))
        df[col] = df[col].clip(upper=cap_val)
        stats["skew_after"][col] = round(float(df[col].skew()), 3)

    df["Monetary"] = df["Monetary"].round(2)
    df["IsRFMOutlier"] = (
        (df["Monetary_Raw"] > df["Monetary_Raw"].quantile(upper_quantile))
        | (df["Frequency_Raw"] > df["Frequency_Raw"].quantile(upper_quantile))
    )
    return df, stats
