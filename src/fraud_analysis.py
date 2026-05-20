"""
Credit Card Fraud Detection
===========================
Detects fraudulent transactions in a highly imbalanced setting (~0.4% fraud).
Compares a Logistic Regression baseline with a Gradient Boosting classifier,
evaluates with precision-recall (not accuracy), and runs a cost-sensitive
threshold sweep that translates the model into a business decision rule.

Author: Juan Jacobo Mena Garcia
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RNG = np.random.default_rng(7)
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")


def generate_transactions(n: int = 60_000, fraud_rate: float = 0.004) -> pd.DataFrame:
    """Synthetic transaction stream with realistic fraud patterns."""
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud

    # Legitimate transactions
    legit = pd.DataFrame({
        "amount":          RNG.lognormal(3.2, 1.0, n_legit).round(2),
        "hour":            RNG.choice(range(24), n_legit, p=_business_hour_probs()),
        "merchant_risk":   RNG.beta(1.6, 6.0, n_legit).round(3),
        "distance_km":     RNG.gamma(1.2, 8.0, n_legit).round(1),
        "n_tx_24h":        RNG.poisson(2.5, n_legit),
        "avg_amount_30d":  RNG.lognormal(3.2, 0.6, n_legit).round(2),
        "card_present":    RNG.binomial(1, 0.78, n_legit),
        "is_fraud":        0,
    })

    # Fraudulent transactions — partly overlap with legit (real-world realism)
    fraud = pd.DataFrame({
        "amount":          RNG.lognormal(3.9, 1.3, n_fraud).round(2),
        "hour":            RNG.choice(range(24), n_fraud, p=_night_hour_probs()),
        "merchant_risk":   RNG.beta(2.8, 3.0, n_fraud).round(3),
        "distance_km":     RNG.gamma(2.2, 20.0, n_fraud).round(1),
        "n_tx_24h":        RNG.poisson(5, n_fraud),
        "avg_amount_30d":  RNG.lognormal(3.1, 0.6, n_fraud).round(2),
        "card_present":    RNG.binomial(1, 0.42, n_fraud),
        "is_fraud":        1,
    })

    df = pd.concat([legit, fraud], ignore_index=True)
    df["amount_zscore"] = (df["amount"] - df["avg_amount_30d"]) / df["avg_amount_30d"].clip(lower=1)
    df["amount_zscore"] = df["amount_zscore"].round(3)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def _business_hour_probs():
    p = np.array([0.5] * 6 + [1.5, 2.0, 2.5, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 2.8, 2.5, 2.0, 1.7, 1.5, 1.0, 0.8, 0.6])
    return p / p.sum()


def _night_hour_probs():
    p = np.array([3.0, 3.0, 3.0, 2.5, 2.0, 1.5, 1.0, 0.8, 0.6, 0.5, 0.4, 0.4, 0.5, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 3.0])
    return p / p.sum()


def plot_eda(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    sample = pd.concat([df[df.is_fraud == 0].sample(3000, random_state=1),
                        df[df.is_fraud == 1]], ignore_index=True)
    sns.histplot(data=sample, x="amount", hue="is_fraud", bins=60,
                 log_scale=(True, False), kde=False, stat="density",
                 common_norm=False, ax=axes[0, 0])
    axes[0, 0].set_title("Transaction amount distribution (log scale)")

    hour_rate = df.groupby("hour")["is_fraud"].mean()
    sns.barplot(x=hour_rate.index, y=hour_rate.values, color="steelblue", ax=axes[0, 1])
    axes[0, 1].set_title("Fraud rate by hour of day")
    axes[0, 1].set_xlabel("Hour")
    axes[0, 1].set_ylabel("Fraud rate")

    sns.kdeplot(data=sample, x="merchant_risk", hue="is_fraud",
                fill=True, common_norm=False, ax=axes[1, 0])
    axes[1, 0].set_title("Merchant risk score density by class")

    sns.scatterplot(data=sample, x="distance_km", y="amount_zscore",
                    hue="is_fraud", alpha=0.5, ax=axes[1, 1])
    axes[1, 1].set_yscale("symlog")
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_title("Distance-from-home vs amount z-score")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_summary.png", dpi=130)
    plt.close()


def evaluate(name, model, X_test, y_test):
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    auc = roc_auc_score(y_test, probs)
    ap = average_precision_score(y_test, probs)
    print(f"\n=== {name} ===")
    print(f"ROC AUC: {auc:.3f}   |   PR AUC (Average Precision): {ap:.3f}")
    print(classification_report(y_test, preds, digits=3))
    return {"name": name, "auc": auc, "ap": ap, "probs": probs, "preds": preds}


def plot_pr_curves(results, y_test) -> None:
    plt.figure(figsize=(7, 6))
    for r in results:
        prec, rec, _ = precision_recall_curve(y_test, r["probs"])
        plt.plot(rec, prec, label=f"{r['name']} (AP = {r['ap']:.3f})")
    base = y_test.mean()
    plt.axhline(base, color="gray", linestyle="--", label=f"Base rate = {base:.3%}")
    plt.xlabel("Recall (fraud caught)")
    plt.ylabel("Precision (alerts that are real fraud)")
    plt.title("Precision–Recall curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pr_curves.png", dpi=130)
    plt.close()


def plot_confusion(result, y_test) -> None:
    cm = confusion_matrix(y_test, result["preds"])
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Legit", "Fraud"],
                yticklabels=["Legit", "Fraud"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion matrix — {result['name']}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=130)
    plt.close()


def cost_sensitive_sweep(probs, y_test, amounts, fp_cost: float = 4.0):
    """Sweep threshold; cost = $4 per false-positive review + lost amount per missed fraud."""
    rows = []
    for t in np.arange(0.05, 0.95, 0.05):
        preds = (probs >= t).astype(int)
        tp = int(((preds == 1) & (y_test == 1)).sum())
        fp = int(((preds == 1) & (y_test == 0)).sum())
        fn = int(((preds == 0) & (y_test == 1)).sum())
        missed_loss = float(amounts[(preds == 0) & (y_test == 1)].sum())
        review_cost = fp * fp_cost
        total_cost = missed_loss + review_cost
        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)
        rows.append({
            "threshold": round(t, 2),
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "false_positives": fp,
            "missed_fraud_loss_usd": round(missed_loss, 0),
            "review_cost_usd": round(review_cost, 0),
            "total_cost_usd": round(total_cost, 0),
        })
    return pd.DataFrame(rows)


def plot_cost_curve(impact: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(impact["threshold"], impact["missed_fraud_loss_usd"], "o-",
            label="Missed fraud (loss)", color="crimson")
    ax.plot(impact["threshold"], impact["review_cost_usd"], "s-",
            label="Review cost (false positives)", color="steelblue")
    ax.plot(impact["threshold"], impact["total_cost_usd"], "^-",
            label="Total cost", color="black", linewidth=2)
    best = impact.loc[impact["total_cost_usd"].idxmin()]
    ax.axvline(best["threshold"], color="green", linestyle="--",
               label=f"Optimum @ {best['threshold']}")
    ax.set_xlabel("Alert threshold (P(fraud))")
    ax.set_ylabel("USD")
    ax.set_title("Cost-sensitive threshold sweep")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cost_curve.png", dpi=130)
    plt.close()
    return best


def main() -> None:
    print("Generating synthetic transaction stream...")
    df = generate_transactions(60_000, 0.004)
    df.to_csv(DATA_DIR / "transactions.csv", index=False)
    print(f"Rows: {len(df):,}   fraud rate: {df['is_fraud'].mean():.3%}\n")

    plot_eda(df)

    feature_cols = ["amount", "hour", "merchant_risk", "distance_km",
                    "n_tx_24h", "avg_amount_30d", "card_present", "amount_zscore"]
    X = df[feature_cols]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    test_amounts = X_test["amount"].values

    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ]).fit(X_train, y_train)

    gbm = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.1, random_state=42
    ).fit(X_train, y_train)

    res_lr = evaluate("Logistic Regression", logreg, X_test, y_test)
    res_gb = evaluate("Gradient Boosting", gbm, X_test, y_test)

    plot_pr_curves([res_lr, res_gb], y_test)
    plot_confusion(res_gb, y_test)

    impact = cost_sensitive_sweep(res_gb["probs"], y_test.values, test_amounts)
    impact.to_csv(OUT_DIR / "cost_sensitive_threshold.csv", index=False)
    best = plot_cost_curve(impact)
    print("\nOptimum threshold (minimum total cost):")
    print(best.to_string())
    print("\nAll outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
