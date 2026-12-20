"""
Step 2: Train ML model on generated data.
Run: python 2_model_train.py
"""
import pandas as pd
import numpy as np
import json
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix
)

def train():
    os.makedirs("models", exist_ok=True)

    # ---- Load data ----
    df = pd.read_csv("data/loan_data.csv")
    X = df.drop(columns=["approved"])
    y = df["approved"]

    feature_names = X.columns.tolist()

    # ---- Train/test split ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ---- Build pipeline ----
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    # ---- Train ----
    pipeline.fit(X_train, y_train)

    # ---- Evaluate ----
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "feature_names": feature_names,
    }

    print("=" * 50)
    print("📊 Model Evaluation")
    print("=" * 50)
    for k, v in metrics.items():
        if k not in ("confusion_matrix", "feature_names"):
            print(f"{k:12s}: {v:.4f}")
    print(f"\nConfusion Matrix:\n{np.array(metrics['confusion_matrix'])}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Rejected", "Approved"]))

    # ---- Feature importance ----
    importances = pipeline.named_steps["clf"].feature_importances_
    fi = sorted(zip(feature_names, importances),
                key=lambda x: x[1], reverse=True)
    print("\n🔍 Top Feature Importances:")
    for name, score in fi:
        print(f"  {name:22s}: {score:.4f}")

    # ---- Save artifacts ----
    joblib.dump(pipeline, "models/loan_model.pkl")
    joblib.dump(pipeline.named_steps["scaler"], "models/scaler.pkl")
    with open("models/model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n✅ Model saved to models/loan_model.pkl")
    print("✅ Scaler saved to models/scaler.pkl")
    print("✅ Metrics saved to models/model_metrics.json")


if __name__ == "__main__":
    train()