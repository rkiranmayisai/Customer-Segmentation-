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
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd

from src.cleaning import clean_telco_customers, clean_transactions, detect_schema_type
from src.clustering import fit_kmeans_rfm, segment_telco_customers
from src.generate_dataset import generate_ecommerce_dataset
from src.rfm import compute_rfm, treat_rfm_outliers


BASE_DIR = Path(__file__).resolve().parent
DEMO_DATASET_PATH = BASE_DIR / "data" / "ecommerce_transactions.csv"
EXPORT_PATH = BASE_DIR / "data" / "dim_customers_rfm.csv"

app = FastAPI(title="Customer Segmentation Intelligence API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _analyze_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Route DataFrame through either the RFM pipeline or Telco pipeline."""
    schema_type = detect_schema_type(df)

    if schema_type == "rfm_transactions":
        clean_tx, cleaning_report = clean_transactions(df)
        rfm_df = compute_rfm(clean_tx)
        rfm_treated, rfm_outlier_stats = treat_rfm_outliers(rfm_df)
        out = fit_kmeans_rfm(rfm_treated)

        segmented_df: pd.DataFrame = out["segmented_df"]
        profiles_df: pd.DataFrame = out["profiles_df"]
        metrics: dict[str, Any] = out["metrics"]

        # Persist latest segmented customer table for download
        EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        segmented_df.to_csv(EXPORT_PATH, index=False)

        total_revenue = round(float(clean_tx["TotalAmount"].sum()), 2)
        avg_freq = round(float(rfm_df["Frequency"].mean()), 2)
        avg_monetary = round(float(rfm_df["Monetary"].mean()), 2)

        segments_counts = {
            row["Segment"]: int(row["CustomerCount"]) for _, row in profiles_df.iterrows()
        }
        revenue_by_segment = {
            row["Segment"]: round(float(row["TotalRevenue"]), 2)
            for _, row in profiles_df.iterrows()
        }
        category_revenue = (
            clean_tx.groupby("Category")["TotalAmount"]
            .sum()
            .sort_values(ascending=False)
            .round(2)
            .to_dict()
        )

        return {
            "mode": "rfm",
            "cleaning": cleaning_report,
            "outlierStats": rfm_outlier_stats,
            "stats": {
                "totalCustomers": int(len(segmented_df)),
                "totalRevenue": total_revenue,
                "avgFrequency": avg_freq,
                "avgMonetary": avg_monetary,
                "silhouetteScore": metrics["silhouette_score"],
                "optimalK": metrics["optimal_k"],
            },
            "segments": segments_counts,
            "secondaryChart": {
                "title": "Revenue by Customer Segment ($)",
                "labels": list(revenue_by_segment.keys()),
                "values": list(revenue_by_segment.values()),
            },
            "categoryRevenue": category_revenue,
            "kEvaluation": metrics["k_evaluation"],
            "profiles": profiles_df.to_dict(orient="records"),
        }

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

    return {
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


@app.post("/process")
async def process_data(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a CSV.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        if df.empty:
            raise HTTPException(status_code=400, detail="The CSV file is empty.")
        return _analyze_dataframe(df)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/demo")
async def run_demo_dataset() -> dict[str, Any]:
    """Run segmentation on the built-in 11,793-row e-commerce transaction dataset."""
    if not DEMO_DATASET_PATH.exists():
        generate_ecommerce_dataset(DEMO_DATASET_PATH)
    df = pd.read_csv(DEMO_DATASET_PATH)
    return _analyze_dataframe(df)


@app.get("/api/export-segments")
async def export_segments():
    """Download the latest segmented customer RFM table."""
    if not EXPORT_PATH.exists():
        if not DEMO_DATASET_PATH.exists():
            generate_ecommerce_dataset(DEMO_DATASET_PATH)
        _analyze_dataframe(pd.read_csv(DEMO_DATASET_PATH))
    return FileResponse(
        path=EXPORT_PATH,
        filename="customer_rfm_segments.csv",
        media_type="text/csv",
    )


app.mount("/", StaticFiles(directory=str(BASE_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
