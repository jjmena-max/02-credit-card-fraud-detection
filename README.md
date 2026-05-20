# Credit Card Fraud Detection

Imbalanced-classification pipeline for transaction-level fraud detection.
Treats the problem the way a card-issuer's anti-fraud team treats it: optimise
**precision-recall** under heavy class imbalance, then translate the model
into a **cost-sensitive alerting rule**.

> **Why this matters.** Accuracy is meaningless when fraud is 0.4% of volume —
> a model that predicts "never fraud" scores 99.6% accuracy and is useless.
> This project shows what to look at instead and how to pick a decision
> threshold that minimises real money loss.

---

## Tech stack

`Python 3.13` · `scikit-learn` (GradientBoostingClassifier) · `pandas` · `matplotlib` · `seaborn`

## Dataset

Synthetic transaction stream of **60,000 rows** with a **0.4% fraud base rate**,
generated to overlap realistically with legitimate traffic.

| Field | Description |
| --- | --- |
| `amount` | Transaction amount (USD) |
| `hour` | Hour of day (0–23) |
| `merchant_risk` | Pre-scored merchant risk (0–1) |
| `distance_km` | Distance from cardholder's home |
| `n_tx_24h` | Transactions in the last 24h on this card |
| `avg_amount_30d` | Rolling 30-day average amount |
| `card_present` | 1 if physical card was used |
| `amount_zscore` | `(amount − avg_amount_30d) / avg_amount_30d` |
| `is_fraud` | **Target** |

Fraud patterns embedded in the generator:

- Skew toward **off-hours** (late night).
- Higher **merchant risk** and **distance from home**.
- More likely **card-not-present**.
- Larger relative **amount z-score** against the cardholder's baseline.

These signals **overlap** with legitimate traffic — there is no clean separation,
which is the point of the project.

---

## Run

```bash
pip install -r requirements.txt
python src/fraud_analysis.py
```

---

## Exploratory analysis

![EDA](outputs/eda_summary.png)

- **Hour of day**: fraud rate doubles between midnight and 6 AM.
- **Merchant risk**: the densities barely overlap above 0.6.
- **Distance + amount z-score**: a long tail of "far from home + much bigger
  than usual" transactions is almost entirely fraud.

---

## Why precision–recall, not accuracy

| Metric | Logistic Regression | Gradient Boosting |
| --- | --- | --- |
| Accuracy | 0.950 | 0.997 |
| ROC AUC | **0.976** | 0.950 |
| **PR AUC (Average Precision)** | **0.541** | 0.471 |
| Recall (fraud) @ 0.5 cutoff | 0.85 | 0.38 |
| Precision (fraud) @ 0.5 cutoff | 0.07 | 0.64 |

Accuracy is dominated by the 99.6% legitimate class and tells us nothing.
**PR AUC** is the right summary metric here.

![PR curves](outputs/pr_curves.png) ![Confusion matrix](outputs/confusion_matrix.png)

---

## Business view — cost-sensitive threshold

A fraud alert costs the bank ~**$4** in analyst-review time. A missed fraud
costs the bank the **transaction amount** (lost-funds liability under most card
schemes). We sweep the alert threshold and pick the cutoff that minimises
`review_cost + missed_fraud_loss`:

![Cost curve](outputs/cost_curve.png)

| Best threshold | Recall | Precision | False positives | Missed fraud (USD) | Total cost (USD) |
| --- | --- | --- | --- | --- | --- |
| **0.20** | 0.50 | 0.58 | 22 | 2,378 | **2,466** |

This is the **business answer** the model produces: alert at `P(fraud) ≥ 0.20`,
flag ~80 transactions per 15k, catch half the fraud, lose ~$2.5k vs the ~$5k
loss of doing nothing on this slice.

Full sweep is committed in [`outputs/cost_sensitive_threshold.csv`](outputs/cost_sensitive_threshold.csv).

---

## What I would do next in production

1. **Stream-based features**: velocity (tx-per-card-per-hour), device fingerprints, IP geolocation.
2. **Two-stage system**: cheap model triages 100% of traffic → expensive model only re-scores top-1%.
3. **Champion–challenger** for retraining: shadow-evaluate new models against the live one before promotion.
4. **Concept drift**: fraud rings adapt, so monthly retraining + PSI monitoring on inputs.

---

## Repository structure

```
02-credit-card-fraud-detection/
├── README.md
├── requirements.txt
├── data/
│   └── transactions.csv
├── src/
│   └── fraud_analysis.py
└── outputs/
    ├── eda_summary.png
    ├── pr_curves.png
    ├── confusion_matrix.png
    ├── cost_curve.png
    └── cost_sensitive_threshold.csv
```

---

**Author** — Juan Jacobo Mena García · Economist, junior data analyst
[LinkedIn](https://www.linkedin.com/in/jacobomena-data/) · jacobomena103@gmail.com
