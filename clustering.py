"""Feature scaling, K-Means clustering, Elbow & Silhouette evaluation,
customer profiling, and business recommendations.
"""

from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.preprocessing import StandardScaler


RFM_FEATURES = ["Recency", "Frequency", "Monetary"]

SEGMENT_PLAYBOOK: dict[str, dict[str, str]] = {
    "Champions": {
        "description": "Most recent buyers with highest purchase frequency and top lifetime spend.",
        "goal": "Maximize retention, advocacy, and high-margin cross-selling.",
        "recommendation": "Enroll in VIP loyalty tier, offer early product access, referral incentives, and concierge support — avoid unnecessary discounting.",
        "channel": "Email + Mobile Push + VIP Portal",
    },
    "Loyal Customers": {
        "description": "Consistent repeat buyers with strong spend and healthy purchase cadence.",
        "goal": "Increase average order value (AOV) and upgrade to Champions.",
        "recommendation": "Run personalized bundle upsells, tiered points milestones, and subscription/auto-replenish offers.",
        "channel": "Email + In-App Recommendations",
    },
    "Potential Loyalists": {
        "description": "Recent or newer customers with moderate spend but low repeat frequency so far.",
        "goal": "Convert first/second-time buyers into habitual repeat shoppers.",
        "recommendation": "Trigger 14-day post-purchase onboarding flow, second-order incentive voucher, and category discovery emails.",
        "channel": "Email + Retargeting Ads",
    },
    "At Risk / Hibernating": {
        "description": "Long time since last purchase, low order frequency, and declining spend.",
        "goal": "Win back recoverable revenue and diagnose churn drivers.",
        "recommendation": "Launch automated win-back campaign with time-limited offer, feedback survey, and highlight new arrivals in past preferred category.",
        "channel": "Automated Win-Back Email + SMS",
    },
}


def scale_rfm_features(rfm_df: pd.DataFrame) -> tuple[np.ndarray, StandardScaler, pd.DataFrame]:
    """Apply log1p transformation to reduce right-skewness and StandardScaler
    so Recency, Frequency, and Monetary contribute equally to Euclidean distance.
    """
    log_df = pd.DataFrame(index=rfm_df.index)
    for col in RFM_FEATURES:
        log_df[f"{col}_Log"] = np.log1p(rfm_df[col].clip(lower=0))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(log_df)
    return X_scaled, scaler, log_df


def evaluate_k_range(
    X_scaled: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate K-Means across k_min..k_max using Inertia (Elbow) and Silhouette Score."""
    n_samples = len(X_scaled)
    max_feasible_k = min(k_max, n_samples - 1)
    if max_feasible_k < k_min:
        raise ValueError(f"Need at least {k_min + 1} samples to evaluate clustering; got {n_samples}.")

    records: list[dict[str, float | int]] = []
    for k in range(k_min, max_feasible_k + 1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = model.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        ch = float(calinski_harabasz_score(X_scaled, labels))
        records.append(
            {
                "k": int(k),
                "inertia": round(float(model.inertia_), 2),
                "silhouette_score": round(sil, 4),
                "calinski_harabasz": round(ch, 2),
            }
        )
    return pd.DataFrame(records)


def select_optimal_k(eval_df: pd.DataFrame, min_business_k: int = 3, max_business_k: int = 6) -> int:
    """Select the optimal cluster count within business-actionable bounds
    by maximizing Silhouette Score.
    """
    candidates = eval_df[
        (eval_df["k"] >= min_business_k) & (eval_df["k"] <= max_business_k)
    ]
    if candidates.empty:
        candidates = eval_df
    best_row = candidates.sort_values(
        by=["silhouette_score", "k"], ascending=[False, True]
    ).iloc[0]
    return int(best_row["k"])


def _assign_segment_personas(
    rfm_with_clusters: pd.DataFrame,
    X_scaled: np.ndarray,
) -> dict[int, str]:
    """Map numeric cluster IDs to business segment names deterministically
    using scaled centroid coordinates.

    For k == 4, maps into the 4 standard RFM personas:
    - Champions (best value & recency)
    - At Risk / Hibernating (worst recency & lowest value)
    - Among remaining 2: lower recency -> Potential Loyalists vs higher frequency -> Loyal Customers
    """
    cluster_ids = sorted(rfm_with_clusters["Cluster"].unique())
    k = len(cluster_ids)

    # Compute mean z-score per cluster: [-z_Recency, +z_Frequency, +z_Monetary]
    scaled_df = pd.DataFrame(X_scaled, columns=["zR", "zF", "zM"], index=rfm_with_clusters.index)
    scaled_df["Cluster"] = rfm_with_clusters["Cluster"]
    centroids = scaled_df.groupby("Cluster")[["zR", "zF", "zM"]].mean()
    centroids["value_score"] = (-centroids["zR"]) + centroids["zF"] + centroids["zM"]

    if k == 4:
        ordered = centroids.sort_values("value_score", ascending=False).index.tolist()
        champions_id = int(ordered[0])
        at_risk_id = int(ordered[-1])
        middle = [int(cid) for cid in ordered[1:3]]
        # Between the two middle clusters, higher frequency+monetary is Loyal Customers;
        # more recent / lower frequency is Potential Loyalists.
        mid_a, mid_b = middle[0], middle[1]
        if (centroids.loc[mid_a, "zF"] + centroids.loc[mid_a, "zM"]) >= (
            centroids.loc[mid_b, "zF"] + centroids.loc[mid_b, "zM"]
        ):
            loyal_id, potential_id = mid_a, mid_b
        else:
            loyal_id, potential_id = mid_b, mid_a

        return {
            champions_id: "Champions",
            loyal_id: "Loyal Customers",
            potential_id: "Potential Loyalists",
            at_risk_id: "At Risk / Hibernating",
        }

    # Generic deterministic mapping for any k != 4
    ordered = centroids.sort_values("value_score", ascending=False).index.tolist()
    tier_names = ["Champions", "Loyal Customers", "Potential Loyalists", "Need Attention", "At Risk / Hibernating"]
    mapping: dict[int, str] = {}
    for rank, cid in enumerate(ordered):
        if rank == len(ordered) - 1 and k >= 2:
            mapping[int(cid)] = "At Risk / Hibernating"
        elif rank < len(tier_names) - 1:
            mapping[int(cid)] = tier_names[rank]
        else:
            mapping[int(cid)] = f"Segment {rank + 1}"
    return mapping


def build_segment_profiles(segmented_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate KPIs and attach business recommendations per segment."""
    total_customers = len(segmented_df)
    total_revenue = float(segmented_df["Monetary_Raw"].sum()) if "Monetary_Raw" in segmented_df.columns else float(segmented_df["Monetary"].sum())
    mon_col = "Monetary_Raw" if "Monetary_Raw" in segmented_df.columns else "Monetary"
    freq_col = "Frequency_Raw" if "Frequency_Raw" in segmented_df.columns else "Frequency"
    rec_col = "Recency_Raw" if "Recency_Raw" in segmented_df.columns else "Recency"

    grouped = (
        segmented_df.groupby(["Cluster", "Segment"], as_index=False)
        .agg(
            CustomerCount=("CustomerID", "count"),
            TotalRevenue=(mon_col, "sum"),
            AvgRecencyDays=(rec_col, "mean"),
            AvgFrequency=(freq_col, "mean"),
            AvgMonetary=(mon_col, "mean"),
            MedianMonetary=(mon_col, "median"),
            AvgOrderValue=("AvgOrderValue", "mean"),
            AvgRFMScore=("RFM_Score", "mean"),
        )
    )

    grouped["CustomerSharePct"] = ((grouped["CustomerCount"] / total_customers) * 100).round(2)
    grouped["RevenueSharePct"] = (
        ((grouped["TotalRevenue"] / total_revenue) * 100).round(2) if total_revenue > 0 else 0.0
    )

    for col in ["TotalRevenue", "AvgRecencyDays", "AvgFrequency", "AvgMonetary", "MedianMonetary", "AvgOrderValue", "AvgRFMScore"]:
        grouped[col] = grouped[col].round(2)

    grouped["PersonaDescription"] = grouped["Segment"].map(
        lambda s: SEGMENT_PLAYBOOK.get(s, {}).get("description", "Behavioral customer cohort.")
    )
    grouped["BusinessGoal"] = grouped["Segment"].map(
        lambda s: SEGMENT_PLAYBOOK.get(s, {}).get("goal", "Optimize retention and basket size.")
    )
    grouped["RecommendedAction"] = grouped["Segment"].map(
        lambda s: SEGMENT_PLAYBOOK.get(s, {}).get("recommendation", "Tailor offers to purchase cadence.")
    )
    grouped["PreferredChannel"] = grouped["Segment"].map(
        lambda s: SEGMENT_PLAYBOOK.get(s, {}).get("channel", "Email")
    )

    return grouped.sort_values("TotalRevenue", ascending=False).reset_index(drop=True)


def fit_kmeans_rfm(
    rfm_df: pd.DataFrame,
    n_clusters: int | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Scale RFM features, run Elbow/Silhouette evaluation, fit K-Means,
    compute PCA 2D projection, and generate segment profiles.
    """
    X_scaled, scaler, log_df = scale_rfm_features(rfm_df)
    eval_df = evaluate_k_range(X_scaled, k_min=2, k_max=min(10, len(rfm_df) - 1), random_state=random_state)

    chosen_k = n_clusters if n_clusters is not None else select_optimal_k(eval_df)
    chosen_k = max(2, min(chosen_k, len(rfm_df) - 1))

    kmeans = KMeans(n_clusters=chosen_k, random_state=random_state, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    sil_score = float(silhouette_score(X_scaled, clusters))

    result_df = rfm_df.copy()
    result_df["Cluster"] = clusters
    persona_map = _assign_segment_personas(result_df, X_scaled)
    result_df["Segment"] = result_df["Cluster"].map(persona_map)

    # 2D PCA projection for cluster visualization
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    result_df["PCA_1"] = np.round(coords[:, 0], 4)
    result_df["PCA_2"] = np.round(coords[:, 1], 4)

    profiles_df = build_segment_profiles(result_df)

    metrics = {
        "optimal_k": int(chosen_k),
        "silhouette_score": round(sil_score, 4),
        "inertia": round(float(kmeans.inertia_), 2),
        "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, clusters)), 2),
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "k_evaluation": eval_df.to_dict(orient="records"),
    }

    return {
        "segmented_df": result_df,
        "profiles_df": profiles_df,
        "eval_df": eval_df,
        "metrics": metrics,
        "scaler": scaler,
        "model": kmeans,
        "log_df": log_df,
    }


def segment_telco_customers(
    clean_df: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run K-Means clustering on cleaned Telco subscription data with Elbow/Silhouette
    metrics and centroid-based persona mapping.
    """
    df = clean_df.copy()
    features = ["tenure", "MonthlyCharges"]
    X = df[features].to_numpy(dtype=float)

    if len(df) <= 4:
        df["Segment"] = np.where(df["tenure"] > 40, "Champions", "Potential Loyalists")
        return {
            "segmented_df": df,
            "silhouette_score": None,
            "k_evaluation": [],
            "profiles": [],
        }

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    eval_df = evaluate_k_range(X_scaled, k_min=2, k_max=min(8, len(df) - 1), random_state=random_state)

    k = min(n_clusters, len(df) - 1)
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_scaled)
    sil = round(float(silhouette_score(X_scaled, df["Cluster"])), 4)

    centroids = scaler.inverse_transform(kmeans.cluster_centers_)
    med_tenure = float(np.median(centroids[:, 0]))
    med_charge = float(np.median(centroids[:, 1]))

    cluster_map: dict[int, str] = {}
    used_names: set[str] = set()
    for cid in range(k):
        t_val, c_val = centroids[cid]
        if t_val >= med_tenure and c_val >= med_charge:
            name = "Champions"
        elif t_val >= med_tenure and c_val < med_charge:
            name = "Loyal Customers"
        elif t_val < med_tenure and c_val >= med_charge:
            name = "Potential Loyalists"
        else:
            name = "At Risk / Hibernating"
        if name in used_names:
            for fallback in ["Champions", "Loyal Customers", "Potential Loyalists", "At Risk / Hibernating"]:
                if fallback not in used_names:
                    name = fallback
                    break
        used_names.add(name)
        cluster_map[cid] = name

    df["Segment"] = df["Cluster"].map(cluster_map)

    profiles = []
    for seg_name, grp in df.groupby("Segment"):
        churn_pct = 0.0
        if "Churn" in grp.columns:
            churn_pct = round(
                float(grp["Churn"].astype(str).str.strip().str.lower().isin(["yes", "1", "true"]).mean() * 100),
                1,
            )
        pb = SEGMENT_PLAYBOOK.get(seg_name, {})
        profiles.append(
            {
                "Segment": seg_name,
                "CustomerCount": int(len(grp)),
                "CustomerSharePct": round(len(grp) / len(df) * 100, 2),
                "AvgTenure": round(float(grp["tenure"].mean()), 1),
                "AvgMonthlyCharge": round(float(grp["MonthlyCharges"].mean()), 2),
                "ChurnRatePct": churn_pct,
                "RecommendedAction": pb.get("recommendation", "Tailor retention outreach."),
            }
        )

    return {
        "segmented_df": df,
        "silhouette_score": sil,
        "k_evaluation": eval_df.to_dict(orient="records"),
        "profiles": sorted(profiles, key=lambda r: r["CustomerCount"], reverse=True),
    }
