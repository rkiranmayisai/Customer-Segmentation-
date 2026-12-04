"""Generate a realistic, reproducible e-commerce transaction dataset with
intentional data quality anomalies for demonstrating Pandas cleaning,
outlier treatment, EDA, and RFM customer segmentation.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def generate_ecommerce_dataset(
    output_path: str | Path | None = None,
    n_customers: int = 1200,
    seed: int = 42,
) -> Path:
    """Create a synthetic retail transaction log with realistic RFM archetypes
    and real-world data quality issues (nulls, duplicates, cancellations, outliers).
    """
    rng = np.random.default_rng(seed)
    output_path = (
        Path(output_path)
        if output_path is not None
        else PROJECT_ROOT / "data" / "ecommerce_transactions.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    end_date = pd.Timestamp("2025-12-31")
    start_date = pd.Timestamp("2025-01-01")

    countries = ["United Kingdom", "Germany", "France", "Netherlands", "Spain", "United States"]
    country_weights = [0.62, 0.12, 0.10, 0.06, 0.05, 0.05]

    categories = {
        "Electronics": (45.0, 220.0),
        "Home & Living": (18.0, 85.0),
        "Apparel": (20.0, 75.0),
        "Beauty & Care": (12.0, 48.0),
        "Sports & Outdoors": (25.0, 110.0),
    }
    category_names = list(categories.keys())
    channels = ["Web", "Mobile App", "Marketplace"]
    channel_weights = [0.52, 0.34, 0.14]

    # Assign latent customer archetypes so clustering discovers genuine behavioral structure:
    # 0: Champions (recent, frequent, high spend) ~20%
    # 1: Loyal Customers (fairly recent, steady frequency, solid spend) ~30%
    # 2: Potential Loyalists / New (recent, 1-2 orders, moderate spend) ~25%
    # 3: At-Risk / Hibernating (old last purchase, 1-2 orders, low spend) ~25%
    archetypes = rng.choice([0, 1, 2, 3], size=n_customers, p=[0.20, 0.30, 0.25, 0.25])

    rows: list[dict] = []
    invoice_counter = 500001

    for idx, arch in enumerate(archetypes):
        cust_id = f"CUST-{10001 + idx}"
        cust_country = rng.choice(countries, p=country_weights)
        cust_channel = rng.choice(channels, p=channel_weights)

        if arch == 0:  # Champions
            n_orders = int(rng.integers(7, 16))
            recency_days = int(rng.integers(1, 35))
            qty_range = (2, 7)
            price_mult = 1.35
        elif arch == 1:  # Loyal Customers
            n_orders = int(rng.integers(4, 8))
            recency_days = int(rng.integers(15, 95))
            qty_range = (1, 5)
            price_mult = 1.05
        elif arch == 2:  # Potential Loyalists / New
            n_orders = int(rng.integers(1, 4))
            recency_days = int(rng.integers(2, 55))
            qty_range = (1, 4)
            price_mult = 0.95
        else:  # At-Risk / Hibernating
            n_orders = int(rng.integers(1, 3))
            recency_days = int(rng.integers(140, 340))
            qty_range = (1, 3)
            price_mult = 0.80

        last_order_date = end_date - pd.Timedelta(days=recency_days)
        # Earliest allowed purchase date for this customer
        earliest_date = max(start_date, last_order_date - pd.Timedelta(days=300))
        span_days = max((last_order_date - earliest_date).days, 1)

        order_dates = [last_order_date]
        if n_orders > 1:
            earlier_offsets = rng.integers(1, span_days + 1, size=n_orders - 1)
            for off in earlier_offsets:
                order_dates.append(last_order_date - pd.Timedelta(days=int(off)))

        for o_date in sorted(order_dates):
            inv_no = f"INV-{invoice_counter}"
            invoice_counter += 1
            n_items = int(rng.integers(1, 4))
            chosen_cats = rng.choice(category_names, size=n_items, replace=True)

            for cat in chosen_cats:
                low_p, high_p = categories[cat]
                unit_price = round(float(rng.uniform(low_p, high_p) * price_mult), 2)
                qty = int(rng.integers(qty_range[0], qty_range[1] + 1))

                # Add slight messy casing/whitespace on ~5% of strings
                cat_val = f"  {cat.lower()} " if rng.random() < 0.04 else cat
                country_val = cust_country.lower() if rng.random() < 0.03 else cust_country

                rows.append(
                    {
                        "InvoiceNo": inv_no,
                        "InvoiceDate": o_date.strftime("%Y-%m-%d %H:%M:%S"),
                        "CustomerID": cust_id,
                        "Country": country_val,
                        "Category": cat_val,
                        "Channel": cust_channel,
                        "Quantity": qty,
                        "UnitPrice": unit_price,
                    }
                )

    df = pd.DataFrame(rows)

    # Inject realistic data quality issues for the Pandas cleaning stage:
    # 1. Cancelled / returned orders (~2.5%)
    cancel_idx = rng.choice(df.index, size=max(1, int(len(df) * 0.025)), replace=False)
    df.loc[cancel_idx, "InvoiceNo"] = "C" + df.loc[cancel_idx, "InvoiceNo"].astype(str)
    df.loc[cancel_idx, "Quantity"] = -df.loc[cancel_idx, "Quantity"].abs()

    # 2. Missing CustomerID rows (~2.5%)
    remaining_idx = df.index.difference(cancel_idx)
    null_cust_idx = rng.choice(remaining_idx, size=max(1, int(len(df) * 0.025)), replace=False)
    df.loc[null_cust_idx, "CustomerID"] = np.nan

    # 3. Invalid zero/negative UnitPrice (~0.5%)
    remaining_idx = remaining_idx.difference(null_cust_idx)
    bad_price_idx = rng.choice(remaining_idx, size=max(1, int(len(df) * 0.005)), replace=False)
    df.loc[bad_price_idx, "UnitPrice"] = 0.0

    # 4. Extreme B2B / data-entry outliers (~0.6%)
    remaining_idx = remaining_idx.difference(bad_price_idx)
    outlier_idx = rng.choice(remaining_idx, size=max(1, int(len(df) * 0.006)), replace=False)
    df.loc[outlier_idx[: len(outlier_idx) // 2], "Quantity"] = rng.integers(80, 220, size=len(outlier_idx) // 2)
    df.loc[outlier_idx[len(outlier_idx) // 2 :], "UnitPrice"] = np.round(
        rng.uniform(950.0, 2400.0, size=len(outlier_idx) - len(outlier_idx) // 2), 2
    )

    # 5. Exact duplicate rows (~1.5%)
    dup_sample = df.sample(n=max(1, int(len(df) * 0.015)), random_state=seed)
    df = pd.concat([df, dup_sample], ignore_index=True)

    # Shuffle rows
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    path = generate_ecommerce_dataset()
    generated = pd.read_csv(path)
    print(f"Generated {len(generated):,} rows at {path}")
