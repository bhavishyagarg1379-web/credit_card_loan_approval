"""
Step 1: Generate synthetic credit card loan approval dataset.
Run: python 1_data_generate.py
"""
import numpy as np
import pandas as pd
import os

np.random.seed(42)

def generate_data(n_samples=2000):
    # ---- Generate base features ----
    age = np.random.randint(21, 65, n_samples)
    annual_income = np.random.randint(15000, 200000, n_samples)
    credit_score = np.random.randint(300, 850, n_samples)
    loan_amount = np.random.randint(1000, 50000, n_samples)
    loan_term = np.random.choice([12, 24, 36, 48, 60], n_samples)
    employment_years = np.random.randint(0, 30, n_samples)
    existing_debt = np.random.randint(0, 50000, n_samples)
    num_credit_cards = np.random.randint(0, 10, n_samples)
    num_late_payments = np.random.randint(0, 10, n_samples)
    dependents = np.random.randint(0, 5, n_samples)
    has_mortgage = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    has_default_history = np.random.choice([0, 1], n_samples, p=[0.85, 0.15])

    # ---- Build approval score (business logic) ----
    score = (
        (credit_score - 300) / 550 * 40      # 40% weight
        + (annual_income / 200000) * 20      # 20% weight
        + (employment_years / 30) * 10       # 10% weight
        + (1 - loan_amount / 50000) * 15     # 15% weight
        + (1 - existing_debt / 50000) * 10   # 10% weight
        + (1 - num_late_payments / 10) * 5   # 5% weight
    )
    # Penalties
    score -= has_default_history * 20
    score -= (num_credit_cards > 6) * 5
    # Debt-to-income ratio penalty
    dti = existing_debt / (annual_income + 1)
    score -= np.clip(dti * 30, 0, 20)

    # Add noise
    score += np.random.normal(0, 5, n_samples)

    # Convert score -> approval label
    approved = (score > 55).astype(int)

    df = pd.DataFrame({
        "age": age,
        "annual_income": annual_income,
        "credit_score": credit_score,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "employment_years": employment_years,
        "existing_debt": existing_debt,
        "num_credit_cards": num_credit_cards,
        "num_late_payments": num_late_payments,
        "dependents": dependents,
        "has_mortgage": has_mortgage,
        "has_default_history": has_default_history,
        "approved": approved,
    })

    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_data(2000)
    df.to_csv("data/loan_data.csv", index=False)

    print("✅ Dataset created: data/loan_data.csv")
    print(f"Shape: {df.shape}")
    print(f"\nApproval distribution:\n{df['approved'].value_counts()}")
    print(f"\nApproval rate: {df['approved'].mean()*100:.2f}%")
    print(f"\nFirst 5 rows:\n{df.head()}")