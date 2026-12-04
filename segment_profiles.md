# Customer Segmentation Profiles & Business Recommendations

## 1. Data Cleaning Summary
- **Initial raw rows**: 11,793
- **Cleaned valid rows**: 10,981 (93.11% retained)
- **Missing `CustomerID` removed**: 295
- **Cancelled / non-positive quantity rows removed**: 295
- **Zero/negative `UnitPrice` removed**: 58
- **Duplicate rows removed**: 164
- **Transaction outliers capped (99th pct)**: 34 quantity, 110 unit price

## 2. RFM Outlier Treatment & Clustering Validation
- **Selected Clusters (`k`)**: 4
- **Silhouette Score**: 0.496
- **Inertia (WCSS)**: 618.43
- **RFM Skewness (Before → After 99th-pct Cap)**: Recency: 1.237 → 1.231, Frequency: 1.056 → 1.056, Monetary: 1.584 → 1.545

## 3. Customer Segment Profiles

| Segment | Customers | Share (%) | Total Revenue ($) | Revenue Share (%) | Avg Recency (d) | Avg Frequency | Avg Monetary ($) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Champions | 247 | 20.62% | $2,129,192.16 | 66.55% | 16.28 | 10.88 | $8,620.21 |
| Loyal Customers | 376 | 31.39% | $832,919.26 | 26.03% | 54.91 | 5.26 | $2,215.21 |
| Potential Loyalists | 261 | 21.79% | $140,631.45 | 4.4% | 26.54 | 1.93 | $538.82 |
| At Risk / Hibernating | 314 | 26.21% | $96,851.46 | 3.03% | 236.08 | 1.49 | $308.44 |

## 4. Actionable Business Recommendations

### Champions (20.62% of customers, 66.55% of revenue)
- **Profile**: Most recent buyers with highest purchase frequency and top lifetime spend.
- **Primary Goal**: Maximize retention, advocacy, and high-margin cross-selling.
- **Recommended Action**: Enroll in VIP loyalty tier, offer early product access, referral incentives, and concierge support — avoid unnecessary discounting.
- **Preferred Channel**: Email + Mobile Push + VIP Portal

### Loyal Customers (31.39% of customers, 26.03% of revenue)
- **Profile**: Consistent repeat buyers with strong spend and healthy purchase cadence.
- **Primary Goal**: Increase average order value (AOV) and upgrade to Champions.
- **Recommended Action**: Run personalized bundle upsells, tiered points milestones, and subscription/auto-replenish offers.
- **Preferred Channel**: Email + In-App Recommendations

### Potential Loyalists (21.79% of customers, 4.4% of revenue)
- **Profile**: Recent or newer customers with moderate spend but low repeat frequency so far.
- **Primary Goal**: Convert first/second-time buyers into habitual repeat shoppers.
- **Recommended Action**: Trigger 14-day post-purchase onboarding flow, second-order incentive voucher, and category discovery emails.
- **Preferred Channel**: Email + Retargeting Ads

### At Risk / Hibernating (26.21% of customers, 3.03% of revenue)
- **Profile**: Long time since last purchase, low order frequency, and declining spend.
- **Primary Goal**: Win back recoverable revenue and diagnose churn drivers.
- **Recommended Action**: Launch automated win-back campaign with time-limited offer, feedback survey, and highlight new arrivals in past preferred category.
- **Preferred Channel**: Automated Win-Back Email + SMS
