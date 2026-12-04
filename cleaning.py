"""Data cleaning, validation, and outlier treatment utilities using Pandas."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


REQUIRED_RFM_COLUMNS = {"InvoiceNo", "InvoiceDate", "CustomerID", "Quantity", "UnitPrice"}


def _pick_column(cols: set[str] | pd.Index, *candidates: str) -> str | None:
    for name in candidates:
        if name in cols:
            return name
    return None


def detect_schema_type(df: pd.DataFrame) -> str:
    """Detect whether an uploaded DataFrame follows an RFM transaction schema,
    a pre-aggregated/segmented customer RFM schema, or the legacy Telco schema.
    """
    cols = set(df.columns)
    if REQUIRED_RFM_COLUMNS.issubset(cols):
        return "rfm_transactions"
    if (
        _pick_column(cols, "CustomerID", "customerID") is not None
        and _pick_column(cols, "Recency", "RecencyDays") is not None
        and _pick_column(cols, "Frequency", "OrderCount") is not None
        and _pick_column(cols, "Monetary", "LifetimeSpend") is not None
    ):
        return "rfm_customers"
    if {"tenure", "MonthlyCharges"}.issubset(cols):
        return "telco_churn"
    raise ValueError(
        "Unsupported CSV schema. Expected RFM transactions "
        f"{sorted(REQUIRED_RFM_COLUMNS)}, customer RFM summary "
        "['CustomerID', 'Recency'/'RecencyDays', 'Frequency'/'OrderCount', 'Monetary'/'LifetimeSpend'], "
        "or Telco columns ['tenure', 'MonthlyCharges']."
    )


def _normalize_text_column(series: pd.Series, default_value: str = "Unknown") -> pd.Series:
    """Strip extra whitespace, normalize title case, and fill missing text."""
    cleaned = series.fillna(default_value).astype(str).str.strip()
    cleaned = cleaned.replace({"": default_value, "nan": default_value, "None": default_value})
    return cleaned.str.title()


def compute_iqr_bounds(series: pd.Series, factor: float = 1.5) -> tuple[float, float]:
    """Return lower and upper IQR fence bounds for outlier detection."""
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    return q1 - factor * iqr, q3 + factor * iqr


def clean_transactions(
    raw_df: pd.DataFrame,
    cap_outliers: bool = True,
    upper_quantile: float = 0.99,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw e-commerce transactions and return (clean_df, cleaning_report).

    Steps:
    1. Record initial shape and missing values.
    2. Normalize string columns (InvoiceNo, CustomerID, Country, Category, Channel).
    3. Parse InvoiceDate and numeric columns (Quantity, UnitPrice).
    4. Remove rows with missing CustomerID or invalid InvoiceDate.
    5. Remove cancelled invoices ('C' prefix or Quantity <= 0) and non-positive UnitPrice.
    6. Drop exact duplicates.
    7. Compute TotalAmount and apply percentile/IQR outlier flagging & optional capping.
    """
    df = raw_df.copy()
    initial_rows = len(df)
    missing_before = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}

    # Normalize InvoiceNo & CustomerID strings safely
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["CustomerID"] = df["CustomerID"].where(df["CustomerID"].notna(), np.nan)
    missing_customer_mask = df["CustomerID"].isna() | (
        df["CustomerID"].astype(str).str.strip().isin(["", "nan", "None", "NULL"])
    )
    missing_customer_rows = int(missing_customer_mask.sum())
    df = df.loc[~missing_customer_mask].copy()
    df["CustomerID"] = df["CustomerID"].astype(str).str.strip()

    # Optional categorical enrichment columns
    for col, fallback in [("Country", "Unknown"), ("Category", "General"), ("Channel", "Web")]:
        if col in df.columns:
            df[col] = _normalize_text_column(df[col], fallback)
        else:
            df[col] = fallback

    # Parse dates & numerics
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    invalid_date_rows = int(df["InvoiceDate"].isna().sum())
    df = df.dropna(subset=["InvoiceDate"]).copy()

    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    invalid_numeric_rows = int(df[["Quantity", "UnitPrice"]].isna().any(axis=1).sum())
    df = df.dropna(subset=["Quantity", "UnitPrice"]).copy()

    # Remove cancelled orders & invalid prices
    cancelled_mask = df["InvoiceNo"].str.upper().str.startswith("C") | (df["Quantity"] <= 0)
    cancelled_rows = int(cancelled_mask.sum())
    df = df.loc[~cancelled_mask].copy()

    invalid_price_mask = df["UnitPrice"] <= 0
    invalid_price_rows = int(invalid_price_mask.sum())
    df = df.loc[~invalid_price_mask].copy()

    # Exact duplicate removal
    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # Compute revenue per line item
    df["RawTotalAmount"] = (df["Quantity"] * df["UnitPrice"]).round(2)

    # Transaction-level outlier detection (IQR) & winsorization at 99th percentile
    _, iqr_upper_qty = compute_iqr_bounds(df["Quantity"], factor=1.5)
    _, iqr_upper_price = compute_iqr_bounds(df["UnitPrice"], factor=1.5)
    qty_cap = float(df["Quantity"].quantile(upper_quantile))
    price_cap = float(df["UnitPrice"].quantile(upper_quantile))

    qty_outlier_count = int((df["Quantity"] > qty_cap).sum())
    price_outlier_count = int((df["UnitPrice"] > price_cap).sum())
    df["IsQuantityOutlier"] = df["Quantity"] > iqr_upper_qty
    df["IsPriceOutlier"] = df["UnitPrice"] > iqr_upper_price

    if cap_outliers:
        df["Quantity"] = df["Quantity"].clip(upper=qty_cap)
        df["UnitPrice"] = df["UnitPrice"].clip(upper=price_cap).round(2)

    df["TotalAmount"] = (df["Quantity"] * df["UnitPrice"]).round(2)
    df = df.sort_values("InvoiceDate").reset_index(drop=True)

    cleaning_report = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(df)),
        "rows_removed": int(initial_rows - len(df)),
        "retention_rate_pct": round((len(df) / initial_rows) * 100, 2) if initial_rows else 0.0,
        "missing_values_before": missing_before,
        "missing_customer_id_removed": missing_customer_rows,
        "invalid_dates_removed": invalid_date_rows,
        "invalid_numerics_removed": invalid_numeric_rows,
        "cancelled_or_nonpositive_qty_removed": cancelled_rows,
        "nonpositive_unit_price_removed": invalid_price_rows,
        "duplicate_rows_removed": duplicate_rows,
        "outliers_capped_quantity": qty_outlier_count if cap_outliers else 0,
        "outliers_capped_unit_price": price_outlier_count if cap_outliers else 0,
        "quantity_cap_p99": round(qty_cap, 2),
        "unit_price_cap_p99": round(price_cap, 2),
        "unique_customers": int(df["CustomerID"].nunique()),
        "unique_invoices": int(df["InvoiceNo"].nunique()),
        "date_range": {
            "start": df["InvoiceDate"].min().strftime("%Y-%m-%d") if len(df) else None,
            "end": df["InvoiceDate"].max().strftime("%Y-%m-%d") if len(df) else None,
        },
        "total_revenue_raw": round(float(df["RawTotalAmount"].sum()), 2),
        "total_revenue_cleaned": round(float(df["TotalAmount"].sum()), 2),
    }
    return df, cleaning_report


def clean_telco_customers(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean Telco-style customer DataFrame safely (fixing index alignment on nulls)."""
    df = raw_df.copy()
    initial_rows = len(df)

    df = df.drop_duplicates().copy()
    duplicates_removed = initial_rows - len(df)

    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")

    missing_before = {
        "tenure": int(df["tenure"].isna().sum()),
        "MonthlyCharges": int(df["MonthlyCharges"].isna().sum()),
    }

    # Impute missing numeric values with median rather than dropping silently
    if df["tenure"].isna().any():
        df["tenure"] = df["tenure"].fillna(df["tenure"].median())
    if df["MonthlyCharges"].isna().any():
        df["MonthlyCharges"] = df["MonthlyCharges"].fillna(df["MonthlyCharges"].median())

    # Clip extreme negative/invalid values
    df["tenure"] = df["tenure"].clip(lower=0)
    df["MonthlyCharges"] = df["MonthlyCharges"].clip(lower=0)

    if "Contract" in df.columns:
        df["Contract"] = _normalize_text_column(df["Contract"], "Unknown")
    if "gender" in df.columns:
        df["gender"] = _normalize_text_column(df["gender"], "Unknown")

    report = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(df)),
        "duplicates_removed": int(duplicates_removed),
        "missing_imputed": missing_before,
    }
    return df.reset_index(drop=True), report


def clean_rfm_customers(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and normalize a customer-level RFM summary or pre-segmented table
    (supporting both main.py output columns and Power BI dim_customers_rfm columns).
    """
    df = raw_df.copy()
    initial_rows = len(df)

    id_col = _pick_column(df.columns, "CustomerID", "customerID")
    if id_col and id_col != "CustomerID":
        df["CustomerID"] = df[id_col]

    df["CustomerID"] = df["CustomerID"].where(df["CustomerID"].notna(), np.nan)
    missing_id_mask = df["CustomerID"].isna() | (
        df["CustomerID"].astype(str).str.strip().isin(["", "nan", "None", "NULL"])
    )
    missing_customer_rows = int(missing_id_mask.sum())
    df = df.loc[~missing_id_mask].copy()
    df["CustomerID"] = df["CustomerID"].astype(str).str.strip()

    rec_col = _pick_column(df.columns, "Recency", "RecencyDays")
    freq_col = _pick_column(df.columns, "Frequency", "OrderCount")
    mon_col = _pick_column(df.columns, "Monetary", "LifetimeSpend")

    df["Recency"] = pd.to_numeric(df[rec_col], errors="coerce")
    df["Frequency"] = pd.to_numeric(df[freq_col], errors="coerce")
    df["Monetary"] = pd.to_numeric(df[mon_col], errors="coerce")

    for raw_name, canonical in [
        ("Recency_Raw", "RecencyDays"),
        ("Frequency_Raw", "OrderCount"),
        ("Monetary_Raw", "LifetimeSpend"),
    ]:
        if raw_name in df.columns:
            df[raw_name] = pd.to_numeric(df[raw_name], errors="coerce")
        elif canonical in df.columns:
            df[raw_name] = pd.to_numeric(df[canonical], errors="coerce")

    invalid_mask = (
        df[["Recency", "Frequency", "Monetary"]].isna().any(axis=1)
        | (df["Recency"] < 0)
        | (df["Frequency"] <= 0)
        | (df["Monetary"] < 0)
    )
    invalid_rfm_rows = int(invalid_mask.sum())
    df = df.loc[~invalid_mask].copy()

    duplicate_rows = int(df.duplicated(subset=["CustomerID"]).sum())
    df = df.drop_duplicates(subset=["CustomerID"]).copy()

    # Fill raw columns cleanly if absent or invalid
    for raw_name, fallback_col in [
        ("Recency_Raw", "Recency"),
        ("Frequency_Raw", "Frequency"),
        ("Monetary_Raw", "Monetary"),
    ]:
        if raw_name not in df.columns:
            df[raw_name] = df[fallback_col]
        else:
            df[raw_name] = df[raw_name].fillna(df[fallback_col])

    for col, fallback in [
        ("Country", "Unknown"),
        ("PreferredCategory", "General"),
        ("PreferredChannel", "Web"),
    ]:
        if col in df.columns:
            df[col] = _normalize_text_column(df[col], fallback)
        else:
            df[col] = fallback

    if "AvgOrderValue" in df.columns:
        df["AvgOrderValue"] = pd.to_numeric(df["AvgOrderValue"], errors="coerce")
        df["AvgOrderValue"] = df["AvgOrderValue"].fillna(
            (df["Monetary_Raw"] / df["Frequency_Raw"]).round(2)
        )
    else:
        df["AvgOrderValue"] = (df["Monetary_Raw"] / df["Frequency_Raw"]).round(2)

    has_precomputed_segments = False
    if "Segment" in df.columns:
        seg_clean = df["Segment"].fillna("").astype(str).str.strip()
        if len(df) > 0 and (seg_clean != "").all():
            df["Segment"] = seg_clean
            has_precomputed_segments = True

    outliers_flagged = 0
    if "IsRFMOutlier" in df.columns:
        outliers_flagged = int(
            df["IsRFMOutlier"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"]).sum()
        )

    report = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(df)),
        "rows_removed": int(initial_rows - len(df)),
        "retention_rate_pct": round((len(df) / initial_rows) * 100, 2) if initial_rows else 0.0,
        "missing_customer_id_removed": missing_customer_rows,
        "invalid_rfm_rows_removed": invalid_rfm_rows,
        "duplicate_rows_removed": duplicate_rows,
        "unique_customers": int(df["CustomerID"].nunique()),
        "has_precomputed_segments": has_precomputed_segments,
        "outliers_flagged": outliers_flagged,
    }
    return df.reset_index(drop=True), report
