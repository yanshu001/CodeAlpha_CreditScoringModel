"""
CodeAlpha Machine Learning Internship
Task 1: Credit Scoring Model
--------------------------------------
Objective : Predict an individual's creditworthiness (good/bad credit risk)
            using financial history features.

Approach  : Logistic Regression, Decision Tree, and Random Forest are
            trained and compared using Precision, Recall, F1-Score and
            ROC-AUC.

Note on data: Public credit-scoring datasets (e.g. German Credit / UCI)
require external downloads that are not reachable from this environment.
To keep the project fully reproducible offline, a realistic SYNTHETIC
dataset is generated from well-known credit-risk logic (income, debt,
payment history, utilization, etc.). To use a REAL dataset instead,
simply replace `generate_dataset()` with `pd.read_csv("your_file.csv")`
and keep the same column names, or adjust the FEATURE_COLUMNS list.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, confusion_matrix, classification_report
)

RANDOM_STATE = 42
FEATURE_COLUMNS = [
    "income", "debts", "payment_history_score", "credit_utilization",
    "age", "loan_amount", "num_credit_lines", "missed_payments_12m"
]


def generate_dataset(n_samples: int = 3000) -> pd.DataFrame:
    """Generate a realistic synthetic credit-scoring dataset."""
    rng = np.random.default_rng(RANDOM_STATE)

    income = rng.normal(55000, 20000, n_samples).clip(10000, 200000)
    debts = rng.normal(15000, 10000, n_samples).clip(0, 100000)
    payment_history_score = rng.normal(650, 100, n_samples).clip(300, 850)
    credit_utilization = rng.uniform(0, 1, n_samples)
    age = rng.integers(21, 70, n_samples)
    loan_amount = rng.normal(20000, 12000, n_samples).clip(500, 100000)
    num_credit_lines = rng.integers(0, 15, n_samples)
    missed_payments_12m = rng.poisson(0.8, n_samples).clip(0, 12)

    # Underlying "true" creditworthiness score (logic-based, + noise)
    score = (
        0.00004 * income
        - 0.00006 * debts
        + 0.004 * payment_history_score
        - 1.8 * credit_utilization
        - 0.00003 * loan_amount
        - 0.35 * missed_payments_12m
        + 0.05 * num_credit_lines
        + rng.normal(0, 0.6, n_samples)
    )
    threshold = np.median(score)
    creditworthy = (score > threshold).astype(int)

    df = pd.DataFrame({
        "income": income,
        "debts": debts,
        "payment_history_score": payment_history_score,
        "credit_utilization": credit_utilization,
        "age": age,
        "loan_amount": loan_amount,
        "num_credit_lines": num_credit_lines,
        "missed_payments_12m": missed_payments_12m,
        "creditworthy": creditworthy
    })
    return df


def main():
    print("=" * 60)
    print("TASK 1: CREDIT SCORING MODEL")
    print("=" * 60)

    df = generate_dataset()
    print(f"\nDataset shape: {df.shape}")
    print(f"Class balance:\n{df['creditworthy'].value_counts(normalize=True)}")

    X = df[FEATURE_COLUMNS]
    y = df["creditworthy"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE),
    }

    results = []
    plt.figure(figsize=(7, 6))

    for name, model in models.items():
        if name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]

        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)

        results.append({
            "Model": name, "Precision": precision, "Recall": recall,
            "F1-Score": f1, "ROC-AUC": roc_auc
        })

        print(f"\n--- {name} ---")
        print(classification_report(y_test, y_pred, target_names=["Bad Credit", "Good Credit"]))
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Credit Scoring Models")
    plt.legend()
    plt.tight_layout()
    plt.savefig("roc_curves.png", dpi=150)
    print("\nSaved ROC curve comparison to roc_curves.png")

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)
    print(results_df.to_string(index=False))
    results_df.to_csv("model_comparison_results.csv", index=False)
    print("\nSaved summary table to model_comparison_results.csv")

    # Feature importance from Random Forest
    rf_model = models["Random Forest"]
    importances = pd.Series(rf_model.feature_importances_, index=FEATURE_COLUMNS)
    importances = importances.sort_values(ascending=False)
    print("\nRandom Forest Feature Importances:")
    print(importances.to_string())


if __name__ == "__main__":
    main()
