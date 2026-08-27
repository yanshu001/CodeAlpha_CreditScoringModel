# CodeAlpha_CreditScoringModel

**Machine Learning Internship — CodeAlpha | Task 1: Credit Scoring Model**

## 📌 Objective
Predict an individual's **creditworthiness** (good vs. bad credit risk) using financial history data.

## 🧠 Approach
Three classification algorithms were trained and compared:
- Logistic Regression
- Decision Tree
- Random Forest

## 📊 Dataset
A **synthetic but realistic** dataset (3,000 samples) was generated using well-known credit-risk logic based on:
`income`, `debts`, `payment_history_score`, `credit_utilization`, `age`, `loan_amount`, `num_credit_lines`, `missed_payments_12m`.

> Public datasets such as the UCI German Credit dataset require external downloads not reachable in this environment. To plug in a real dataset, replace `generate_dataset()` in `credit_scoring_model.py` with `pd.read_csv("your_file.csv")` using the same column names (or update `FEATURE_COLUMNS`).

## ⚙️ How to Run
```bash
pip install -r requirements.txt
python credit_scoring_model.py
```

## 📈 Results

| Model | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.86 | 0.86 | 0.86 | **0.933** |
| Random Forest | 0.81 | 0.85 | 0.83 | 0.918 |
| Decision Tree | 0.77 | 0.76 | 0.77 | 0.831 |

**Best model:** Logistic Regression (highest ROC-AUC).

### Top Predictive Features (Random Forest importance)
1. Income
2. Debts
3. Credit Utilization
4. Payment History Score
5. Loan Amount

Outputs generated on running the script:
- `roc_curves.png` — ROC curve comparison across all 3 models
- `model_comparison_results.csv` — metrics table

## 🛠 Tech Stack
Python, scikit-learn, pandas, NumPy, Matplotlib

## 📁 Project Structure
```
CodeAlpha_CreditScoringModel/
├── credit_scoring_model.py
├── requirements.txt
├── README.md
├── roc_curves.png
└── model_comparison_results.csv
```

---
*This project was completed as part of the CodeAlpha Machine Learning Internship.*
