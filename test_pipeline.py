"""Automated test suite for cleaning, RFM engineering, K-Means clustering,
and FastAPI endpoint handling.
"""

from __future__ import annotations

import io
from pathlib import Path
import unittest
import pandas as pd

from main import _analyze_dataframe
from src.cleaning import clean_telco_customers, clean_transactions, detect_schema_type
from src.clustering import fit_kmeans_rfm, segment_telco_customers
from src.rfm import compute_rfm, treat_rfm_outliers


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

        sample_path = Path(__file__).resolve().parent.parent / "sample_customers.csv"
        sample_telco = pd.read_csv(sample_path)
        telco_result = _analyze_dataframe(sample_telco)
        self.assertEqual(telco_result["mode"], "telco")
        self.assertEqual(telco_result["stats"]["totalCustomers"], 30)


if __name__ == "__main__":
    unittest.main()
