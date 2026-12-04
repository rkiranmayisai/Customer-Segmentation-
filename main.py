"""FastAPI backend for SegmentsAI: supports both E-Commerce RFM transaction
segmentation (with Pandas cleaning, outlier treatment, Elbow & Silhouette)
and legacy Telco subscription CSVs.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import pandas as pd

from cleaning import (
    clean_rfm_customers,
    clean_telco_customers,
    clean_transactions,
    detect_schema_type,
)
from clustering import fit_kmeans_rfm, segment_telco_customers, summarize_presegmented_rfm
from generate_dataset import generate_ecommerce_dataset
from pipeline import run_pipeline
from rfm import compute_rfm, treat_rfm_outliers


BASE_DIR = Path(__file__).resolve().parent
DEMO_DATASET_PATH = BASE_DIR / "ecommerce_transactions.csv"
EXPORT_PATH = BASE_DIR / "dim_customers_rfm.csv"
_LATEST_EXPORT_CSV: str | None = None

app = FastAPI(title="Customer Segmentation Intelligence API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_rfm_payload(
    segmented_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    metrics: dict[str, Any],
    cleaning_report: dict[str, Any],
    outlier_stats: dict[str, Any] | None,
    source_type: str,
    total_revenue_override: float | None = None,
    category_revenue: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build the unified dashboard response payload for RFM pipelines."""
    mon_col = "Monetary_Raw" if "Monetary_Raw" in segmented_df.columns else "Monetary"
    freq_col = "Frequency_Raw" if "Frequency_Raw" in segmented_df.columns else "Frequency"

    total_revenue = (
        total_revenue_override
        if total_revenue_override is not None
        else round(float(segmented_df[mon_col].sum()), 2)
    )
    avg_freq = round(float(segmented_df[freq_col].mean()), 2) if len(segmented_df) else 0.0
    avg_monetary = round(float(segmented_df[mon_col].mean()), 2) if len(segmented_df) else 0.0

    segments_counts = {
        row["Segment"]: int(row["CustomerCount"]) for _, row in profiles_df.iterrows()
    }
    revenue_by_segment = {
        row["Segment"]: round(float(row["TotalRevenue"]), 2)
        for _, row in profiles_df.iterrows()
    }

    return {
        "mode": "rfm",
        "sourceType": source_type,
        "cleaning": cleaning_report,
        "outlierStats": outlier_stats,
        "stats": {
            "totalCustomers": int(len(segmented_df)),
            "totalRevenue": total_revenue,
            "avgFrequency": avg_freq,
            "avgMonetary": avg_monetary,
            "silhouetteScore": metrics.get("silhouette_score"),
            "optimalK": metrics["optimal_k"],
        },
        "segments": segments_counts,
        "secondaryChart": {
            "title": "Revenue by Customer Segment ($)",
            "labels": list(revenue_by_segment.keys()),
            "values": list(revenue_by_segment.values()),
        },
        "categoryRevenue": category_revenue or {},
        "kEvaluation": metrics["k_evaluation"],
        "profiles": profiles_df.to_dict(orient="records"),
    }


def _run_analysis(df: pd.DataFrame) -> tuple[dict[str, Any], str | None]:
    """Route DataFrame through transactions RFM, customer RFM, or Telco pipeline.
    Returns (dashboard_payload, optional_csv_export_string) without mutating
    checked-in repository files.
    """
    schema_type = detect_schema_type(df)

    if schema_type == "rfm_transactions":
        clean_tx, cleaning_report = clean_transactions(df)
        rfm_df = compute_rfm(clean_tx)
        rfm_treated, rfm_outlier_stats = treat_rfm_outliers(rfm_df)
        out = fit_kmeans_rfm(rfm_treated)

        segmented_df: pd.DataFrame = out["segmented_df"]
        profiles_df: pd.DataFrame = out["profiles_df"]
        metrics: dict[str, Any] = out["metrics"]

        category_revenue = (
            clean_tx.groupby("Category")["TotalAmount"]
            .sum()
            .sort_values(ascending=False)
            .round(2)
            .to_dict()
        )
        payload = _build_rfm_payload(
            segmented_df=segmented_df,
            profiles_df=profiles_df,
            metrics=metrics,
            cleaning_report=cleaning_report,
            outlier_stats=rfm_outlier_stats,
            source_type="transactions",
            total_revenue_override=round(float(clean_tx["TotalAmount"].sum()), 2),
            category_revenue=category_revenue,
        )
        return payload, segmented_df.to_csv(index=False)

    if schema_type == "rfm_customers":
        clean_cust, cust_report = clean_rfm_customers(df)
        if clean_cust.empty:
            raise ValueError("No valid customer RFM rows remained after cleaning.")

        if cust_report["has_precomputed_segments"]:
            out = summarize_presegmented_rfm(clean_cust)
            outlier_stats = None
            source_type = "customer_rfm_presegmented"
        else:
            rfm_treated, outlier_stats = treat_rfm_outliers(clean_cust)
            out = fit_kmeans_rfm(rfm_treated)
            source_type = "customer_rfm"

        segmented_df = out["segmented_df"]
        payload = _build_rfm_payload(
            segmented_df=segmented_df,
            profiles_df=out["profiles_df"],
            metrics=out["metrics"],
            cleaning_report=cust_report,
            outlier_stats=outlier_stats,
            source_type=source_type,
        )
        return payload, segmented_df.to_csv(index=False)

    # Legacy Telco subscription mode
    clean_telco, telco_report = clean_telco_customers(df)
    telco_out = segment_telco_customers(clean_telco)
    seg_df = telco_out["segmented_df"]

    churn_rate = 0.0
    if "Churn" in seg_df.columns and len(seg_df) > 0:
        churn_rate = round(
            float(
                seg_df["Churn"]
                .astype(str)
                .str.strip()
                .str.lower()
                .isin(["yes", "1", "true"])
                .mean()
                * 100
            ),
            1,
        )

    contracts = (
        seg_df["Contract"].value_counts().to_dict() if "Contract" in seg_df.columns else {}
    )
    segments = seg_df["Segment"].value_counts().to_dict()

    payload = {
        "mode": "telco",
        "cleaning": telco_report,
        "stats": {
            "totalCustomers": int(len(seg_df)),
            "churnRate": churn_rate,
            "avgTenure": round(float(seg_df["tenure"].mean()), 1),
            "avgCharge": round(float(seg_df["MonthlyCharges"].mean()), 2),
            "silhouetteScore": telco_out["silhouette_score"],
            "optimalK": 4,
        },
        "segments": segments,
        "secondaryChart": {
            "title": "Contract Types",
            "labels": list(contracts.keys()),
            "values": list(contracts.values()),
        },
        "kEvaluation": telco_out["k_evaluation"],
        "profiles": telco_out["profiles"],
    }
    return payload, None


def _analyze_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze a DataFrame without overwriting exported repository artifacts."""
    payload, _ = _run_analysis(df)
    return payload


@app.post("/process")
async def process_data(file: UploadFile = File(...)) -> dict[str, Any]:
    global _LATEST_EXPORT_CSV
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a CSV.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        if df.empty:
            raise HTTPException(status_code=400, detail="The CSV file is empty.")
        payload, export_csv = _run_analysis(df)
        _LATEST_EXPORT_CSV = export_csv
        return payload
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/demo")
async def run_demo_dataset() -> dict[str, Any]:
    """Run segmentation on the built-in 11,793-row e-commerce transaction dataset."""
    global _LATEST_EXPORT_CSV
    _LATEST_EXPORT_CSV = None
    if not DEMO_DATASET_PATH.exists():
        generate_ecommerce_dataset(DEMO_DATASET_PATH)
    df = pd.read_csv(DEMO_DATASET_PATH)
    payload, _ = _run_analysis(df)
    return payload


@app.get("/api/export-segments")
async def export_segments():
    """Download the latest segmented customer RFM table."""
    if _LATEST_EXPORT_CSV is not None:
        return Response(
            content=_LATEST_EXPORT_CSV,
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="customer_rfm_segments.csv"'},
        )
    if not EXPORT_PATH.exists():
        run_pipeline(project_root=BASE_DIR)
    return FileResponse(
        path=EXPORT_PATH,
        filename="customer_rfm_segments.csv",
        media_type="text/csv",
    )


app.mount("/", StaticFiles(directory=str(BASE_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
