"""
Step 3: Test the trained model.
Run: python 3_model_test.py
"""
import joblib
import pandas as pd
import numpy as np
import json

MODEL_PATH = "models/loan_model.pkl"
DATA_PATH = "data/loan_data.csv"
METRICS_PATH = "models/model_metrics.json"

FEATURES = [
    "age", "annual_income", "credit_score", "loan_amount", "loan_term",
    "employment_years", "existing_debt", "num_credit_cards",
    "num_late_payments", "dependents", "has_mortgage", "has_default_history"
]


def test_on_dataset():
    print("=" * 55)
    print("🧪 Test 1: Evaluate on the full dataset")
    print("=" * 55)
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["approved"])
    y = df["approved"]

    preds = model.predict(X)
    acc = (preds == y).mean()
    print(f"✅ Training-data accuracy: {acc*100:.2f}%")

    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    print("\nSaved training metrics:")
    for k, v in metrics.items():
        if k not in ("confusion_matrix", "feature_names"):
            print(f"  {k:12s}: {v:.4f}")


def predict_single(model, sample: dict):
    """Predict for a single applicant dict."""
    row = pd.DataFrame([sample])[FEATURES]
    proba = model.predict_proba(row)[0]
    pred = model.predict(row)[0]
    return pred, proba


def test_manual_cases():
    print("\n" + "=" * 55)
    print("🧪 Test 2: Manual applicant cases")
    print("=" * 55)

    model = joblib.load(MODEL_PATH)

    cases = {
        "Strong applicant": {
            "age": 35, "annual_income": 120000, "credit_score": 780,
            "loan_amount": 15000, "loan_term": 36, "employment_years": 10,
            "existing_debt": 5000, "num_credit_cards": 3,
            "num_late_payments": 0, "dependents": 1,
            "has_mortgage": 1, "has_default_history": 0
        },
        "Weak applicant": {
            "age": 24, "annual_income": 22000, "credit_score": 420,
            "loan_amount": 40000, "loan_term": 60, "employment_years": 1,
            "existing_debt": 35000, "num_credit_cards": 8,
            "num_late_payments": 6, "dependents": 3,
            "has_mortgage": 0, "has_default_history": 1
        },
        "Borderline applicant": {
            "age": 45, "annual_income": 55000, "credit_score": 620,
            "loan_amount": 25000, "loan_term": 48, "employment_years": 5,
            "existing_debt": 15000, "num_credit_cards": 4,
            "num_late_payments": 2, "dependents": 2,
            "has_mortgage": 1, "has_default_history": 0
        },
    }

    for name, sample in cases.items():
        pred, proba = predict_single(model, sample)
        decision = "✅ APPROVED" if pred == 1 else "❌ REJECTED"
        print(f"\n{name}:")
        print(f"  Decision   : {decision}")
        print(f"  Confidence : Rejected={proba[0]*100:.1f}% | Approved={proba[1]*100:.1f}%")


def test_batch_predictions():
    print("\n" + "=" * 55)
    print("🧪 Test 3: Batch prediction sample (first 10 rows)")
    print("=" * 55)
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH).head(10)
    X = df.drop(columns=["approved"])
    probas = model.predict_proba(X)[:, 1]
    for i, p in enumerate(probas):
        print(f"Row {i:2d}: Approval Probability = {p*100:6.2f}%")


if __name__ == "__main__":
    test_on_dataset()
    test_manual_cases()
    test_batch_predictions()
    print("\n✅ All tests completed.")