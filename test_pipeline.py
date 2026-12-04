"""Automated test suite for cleaning, RFM engineering, K-Means clustering,
and FastAPI endpoint handling.
"""

from __future__ import annotations

import io
from pathlib import Path
import unittest
import pandas as pd

from main import _analyze_dataframe
from cleaning import clean_telco_customers, clean_transactions, detect_schema_type
from clustering import fit_kmeans_rfm, segment_telco_customers
from rfm import compute_rfm, treat_rfm_outliers


class CustomerSegmentationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.raw_transactions = pd.DataFrame(
            [
                # Valid transactions for 6 customers across distinct profiles
                {"InvoiceNo": "INV-1", "InvoiceDate": "2025-12-20", "CustomerID": "C1", "Country": "uk", "Category": "Electronics", "Channel": "Web", "Quantity": 3, "UnitPrice": 100.0},
                {"InvoiceNo": "INV-2", "InvoiceDate": "2025-12-28", "CustomerID": "C1", "Country": "UK", "Category": "Electronics", "Channel": "Web", "Quantity": 4, "UnitPrice": 120.0},
                {"InvoiceNo": "INV-3", "InvoiceDate": "2025-12-15", "CustomerID": "C2", "Country": "UK", "Category": "Apparel", "Channel": "Web", "Quantity": 2, "UnitPrice": 60.0},
                {"InvoiceNo": "INV-4", "InvoiceDate": "2025-11-20", "CustomerID": "C2", "Country": "UK", "Category": "Apparel", "Channel": "Web", "Quantity": 2, "UnitPrice": 50.0},
                {"InvoiceNo": "INV-5", "InvoiceDate": "2025-12-26", "CustomerID": "C3", "Country": "Germany", "Category": "Home", "Channel": "Mobile App", "Quantity": 1, "UnitPrice": 40.0},
                {"InvoiceNo": "INV-6", "InvoiceDate": "2025-03-01", "CustomerID": "C4", "Country": "France", "Category": "Beauty", "Channel": "Web", "Quantity": 1, "UnitPrice": 15.0},
                {"InvoiceNo": "INV-7", "InvoiceDate": "2025-02-10", "CustomerID": "C5", "Country": "Spain", "Category": "Beauty", "Channel": "Web", "Quantity": 1, "UnitPrice": 12.0},
                {"InvoiceNo": "INV-8", "InvoiceDate": "2025-12-29", "CustomerID": "C6", "Country": "UK", "Category": "Electronics", "Channel": "Web", "Quantity": 5, "UnitPrice": 150.0},
                {"InvoiceNo": "INV-9", "InvoiceDate": "2025-12-30", "CustomerID": "C6", "Country": "UK", "Category": "Electronics", "Channel": "Web", "Quantity": 6, "UnitPrice": 160.0},
                # Dirty rows that must be cleaned:
                {"InvoiceNo": "CINV-10", "InvoiceDate": "2025-12-25", "CustomerID": "C1", "Country": "UK", "Category": "Electronics", "Channel": "Web", "Quantity": -2, "UnitPrice": 100.0},
                {"InvoiceNo": "INV-11", "InvoiceDate": "2025-12-25", "CustomerID": None, "Country": "UK", "Category": "Electronics", "Channel": "Web", "Quantity": 2, "UnitPrice": 50.0},
                {"InvoiceNo": "INV-12", "InvoiceDate": "2025-12-25", "CustomerID": "C2", "Country": "UK", "Category": "Apparel", "Channel": "Web", "Quantity": 1, "UnitPrice": 0.0},
                # Exact duplicate of INV-3
                {"InvoiceNo": "INV-3", "InvoiceDate": "2025-12-15", "CustomerID": "C2", "Country": "UK", "Category": "Apparel", "Channel": "Web", "Quantity": 2, "UnitPrice": 60.0},
            ]
        )

    def test_clean_transactions_removes_invalid_and_duplicates(self) -> None:
        clean_df, report = clean_transactions(self.raw_transactions, cap_outliers=False)
        self.assertEqual(report["missing_customer_id_removed"], 1)
        self.assertEqual(report["cancelled_or_nonpositive_qty_removed"], 1)
        self.assertEqual(report["nonpositive_unit_price_removed"], 1)
        self.assertEqual(report["duplicate_rows_removed"], 1)
        self.assertEqual(len(clean_df), 9)
        self.assertEqual(clean_df.loc[clean_df["InvoiceNo"] == "INV-1", "Country"].iloc[0], "Uk")

    def test_rfm_computation_exact_values(self) -> None:
        clean_df, _ = clean_transactions(self.raw_transactions, cap_outliers=False)
        rfm = compute_rfm(clean_df, snapshot_date=pd.Timestamp("2025-12-31"))
        c1 = rfm[rfm["CustomerID"] == "C1"].iloc[0]
        # C1 last purchase 2025-12-28 -> Recency = 3 days; 2 invoices; Monetary = 3*100 + 4*120 = 780
        self.assertEqual(c1["Recency"], 3)
        self.assertEqual(c1["Frequency"], 2)
        self.assertAlmostEqual(c1["Monetary"], 780.0, places=2)

    def test_kmeans_rfm_elbow_silhouette_and_profiles(self) -> None:
        clean_df, _ = clean_transactions(self.raw_transactions, cap_outliers=False)
        rfm = compute_rfm(clean_df)
        rfm_treated, _ = treat_rfm_outliers(rfm)
        out = fit_kmeans_rfm(rfm_treated, n_clusters=4)
        self.assertEqual(out["metrics"]["optimal_k"], 4)
        self.assertIn("silhouette_score", out["metrics"])
        self.assertGreater(len(out["eval_df"]), 0)
        self.assertEqual(out["profiles_df"]["CustomerCount"].sum(), 6)

    def test_telco_cleaning_handles_missing_values_without_index_crash(self) -> None:
        telco_df = pd.DataFrame(
            [
                {"customerID": 1, "tenure": 1, "MonthlyCharges": 29.85, "Contract": "Month-to-month", "Churn": "No"},
                {"customerID": 2, "tenure": None, "MonthlyCharges": 56.95, "Contract": "One year", "Churn": "No"},
                {"customerID": 3, "tenure": 45, "MonthlyCharges": None, "Contract": "One year", "Churn": "No"},
                {"customerID": 4, "tenure": 60, "MonthlyCharges": 100.0, "Contract": "Two year", "Churn": "No"},
                {"customerID": 5, "tenure": 10, "MonthlyCharges": 85.0, "Contract": "Month-to-month", "Churn": "Yes"},
                {"customerID": 6, "tenure": 2, "MonthlyCharges": 70.0, "Contract": "Month-to-month", "Churn": "Yes"},
            ]
        )
        self.assertEqual(detect_schema_type(telco_df), "telco_churn")
        cleaned, report = clean_telco_customers(telco_df)
        self.assertEqual(report["missing_imputed"]["tenure"], 1)
        out = segment_telco_customers(cleaned)
        self.assertEqual(len(out["segmented_df"]), 6)
        self.assertIsNotNone(out["silhouette_score"])

    def test_analyze_dataframe_both_modes(self) -> None:
        rfm_result = _analyze_dataframe(self.raw_transactions)
        self.assertEqual(rfm_result["mode"], "rfm")
        self.assertIn("kEvaluation", rfm_result)
        self.assertIn("profiles", rfm_result)

        sample_path = Path(__file__).resolve().parent / "sample_customers.csv"
        sample_telco = pd.read_csv(sample_path)
        telco_result = _analyze_dataframe(sample_telco)
        self.assertEqual(telco_result["mode"], "telco")
        self.assertEqual(telco_result["stats"]["totalCustomers"], 30)

    def test_analyze_dataframe_does_not_overwrite_dim_customers_rfm(self) -> None:
        export_path = Path(__file__).resolve().parent / "dim_customers_rfm.csv"
        before_bytes = export_path.read_bytes() if export_path.exists() else None
        _analyze_dataframe(self.raw_transactions)
        after_bytes = export_path.read_bytes() if export_path.exists() else None
        self.assertEqual(before_bytes, after_bytes)

    def test_presegmented_and_summary_rfm_schemas(self) -> None:
        # Variant 1: main.py segmented export format (C1..C6)
        presegmented_df = pd.DataFrame(
            [
                {"CustomerID": "C1", "Recency": 3.0, "Frequency": 2, "Monetary": 780.0, "Recency_Raw": 3, "Frequency_Raw": 2, "Monetary_Raw": 780.0, "AvgOrderValue": 390.0, "R_Score": 5, "F_Score": 3, "M_Score": 4, "RFM_Score": 12, "Cluster": 0, "Segment": "Champions"},
                {"CustomerID": "C2", "Recency": 16.0, "Frequency": 2, "Monetary": 220.0, "Recency_Raw": 16, "Frequency_Raw": 2, "Monetary_Raw": 220.0, "AvgOrderValue": 110.0, "R_Score": 3, "F_Score": 4, "M_Score": 3, "RFM_Score": 10, "Cluster": 0, "Segment": "Champions"},
                {"CustomerID": "C3", "Recency": 5.0, "Frequency": 1, "Monetary": 40.0, "Recency_Raw": 5, "Frequency_Raw": 1, "Monetary_Raw": 40.0, "AvgOrderValue": 40.0, "R_Score": 4, "F_Score": 1, "M_Score": 2, "RFM_Score": 7, "Cluster": 2, "Segment": "Loyal Customers"},
                {"CustomerID": "C4", "Recency": 305.0, "Frequency": 1, "Monetary": 15.0, "Recency_Raw": 305, "Frequency_Raw": 1, "Monetary_Raw": 15.0, "AvgOrderValue": 15.0, "R_Score": 2, "F_Score": 1, "M_Score": 1, "RFM_Score": 4, "Cluster": 1, "Segment": "At Risk / Hibernating"},
                {"CustomerID": "C5", "Recency": 323.05, "Frequency": 1, "Monetary": 12.0, "Recency_Raw": 324, "Frequency_Raw": 1, "Monetary_Raw": 12.0, "AvgOrderValue": 12.0, "R_Score": 1, "F_Score": 2, "M_Score": 1, "RFM_Score": 4, "Cluster": 1, "Segment": "At Risk / Hibernating"},
                {"CustomerID": "C6", "Recency": 1.0, "Frequency": 2, "Monetary": 1646.84, "Recency_Raw": 1, "Frequency_Raw": 2, "Monetary_Raw": 1692.46, "AvgOrderValue": 846.23, "R_Score": 5, "F_Score": 5, "M_Score": 5, "RFM_Score": 15, "Cluster": 0, "Segment": "Champions"},
            ]
        )
        self.assertEqual(detect_schema_type(presegmented_df), "rfm_customers")
        res1 = _analyze_dataframe(presegmented_df)
        self.assertEqual(res1["mode"], "rfm")
        self.assertEqual(res1["sourceType"], "customer_rfm_presegmented")
        self.assertEqual(res1["stats"]["totalCustomers"], 6)
        self.assertAlmostEqual(res1["stats"]["totalRevenue"], 2759.46, places=2)

        # Variant 2: Power BI dim_customers_rfm schema without Segment (runs K-Means)
        pbi_unsegmented = pd.DataFrame(
            [
                {"CustomerID": "P1", "RecencyDays": 3, "OrderCount": 8, "LifetimeSpend": 2500.0},
                {"CustomerID": "P2", "RecencyDays": 12, "OrderCount": 6, "LifetimeSpend": 1800.0},
                {"CustomerID": "P3", "RecencyDays": 30, "OrderCount": 3, "LifetimeSpend": 450.0},
                {"CustomerID": "P4", "RecencyDays": 180, "OrderCount": 1, "LifetimeSpend": 45.0},
                {"CustomerID": "P5", "RecencyDays": 240, "OrderCount": 1, "LifetimeSpend": 30.0},
                {"CustomerID": "P6", "RecencyDays": 5, "OrderCount": 2, "LifetimeSpend": 300.0},
            ]
        )
        self.assertEqual(detect_schema_type(pbi_unsegmented), "rfm_customers")
        res2 = _analyze_dataframe(pbi_unsegmented)
        self.assertEqual(res2["mode"], "rfm")
        self.assertEqual(res2["sourceType"], "customer_rfm")
        self.assertEqual(res2["stats"]["totalCustomers"], 6)


if __name__ == "__main__":
    unittest.main()
