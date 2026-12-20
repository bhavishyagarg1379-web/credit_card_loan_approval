"""
Credit Card Loan Approval System - FastAPI Application
Run: uvicorn app:app --reload
Open: http://127.0.0.1:8000
"""
import joblib
import pandas as pd
import json
import os
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

# ---------- Load model artifacts ----------
MODEL_PATH = "models/loan_model.pkl"
METRICS_PATH = "models/model_metrics.json"

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(
        "Model not found. Run 2_model_train.py first to generate models/loan_model.pkl"
    )

model = joblib.load(MODEL_PATH)

with open(METRICS_PATH) as f:
    metrics = json.load(f)

FEATURES = [
    "age", "annual_income", "credit_score", "loan_amount", "loan_term",
    "employment_years", "existing_debt", "num_credit_cards",
    "num_late_payments", "dependents", "has_mortgage", "has_default_history",
]

# ---------- App setup ----------
app = FastAPI(title="Credit Card Loan Approval API", version="1.0")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


# ---------- Pydantic schema ----------
class Applicant(BaseModel):
    age: int = Field(..., ge=18, le=100)
    annual_income: float = Field(..., ge=0)
    credit_score: int = Field(..., ge=300, le=850)
    loan_amount: float = Field(..., ge=0)
    loan_term: int = Field(..., ge=6, le=120)
    employment_years: int = Field(..., ge=0, le=60)
    existing_debt: float = Field(..., ge=0)
    num_credit_cards: int = Field(..., ge=0, le=30)
    num_late_payments: int = Field(..., ge=0, le=50)
    dependents: int = Field(..., ge=0, le=20)
    has_mortgage: int = Field(..., ge=0, le=1)
    has_default_history: int = Field(..., ge=0, le=1)


# ---------- Routes ----------
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Render the HTML form (Starlette >= 0.29 syntax)."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """Silence the browser's automatic favicon request."""
    return Response(status_code=204)


@app.post("/predict")
async def predict(applicant: Applicant):
    """Predict loan approval for a single applicant."""
    data = applicant.dict()
    row = pd.DataFrame([data])[FEATURES]

    proba = model.predict_proba(row)[0]
    pred = int(model.predict(row)[0])

    if pred == 1:
        decision = "APPROVED"
        risk = "Low" if proba[1] > 0.8 else "Moderate"
    else:
        decision = "REJECTED"
        risk = "High"

    return {
        "decision": decision,
        "approved": pred,
        "approval_probability": round(float(proba[1]) * 100, 2),
        "rejection_probability": round(float(proba[0]) * 100, 2),
        "risk_level": risk,
        "message": (
            f"Your loan application has been {decision.lower()} "
            f"with {proba[1] * 100:.1f}% confidence."
        ),
    }


@app.get("/model-info")
async def model_info():
    """Return model type, feature list, and evaluation metrics."""
    return {
        "model_type": "RandomForestClassifier",
        "features": FEATURES,
        "metrics": {
            k: v for k, v in metrics.items()
            if k not in ("confusion_matrix", "feature_names")
        },
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


# ---------- Optional: allow `python app.py` to work ----------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)