"""CLI inference script for predicting customer churn risk."""

import argparse
from pathlib import Path
import joblib
import pandas as pd


def classify_risk_tier(prob: float) -> str:
    if prob >= 0.75:
        return "CRITICAL"
    if prob >= 0.50:
        return "HIGH"
    if prob >= 0.25:
        return "MODERATE"
    return "LOW"


def predict_customer(customer: dict, model_path: str | Path = "models/churn_model.joblib", threshold: float = 0.50):
    pipeline = joblib.load(model_path)
    X_in = pd.DataFrame([customer])
    prob = float(pipeline.predict_proba(X_in)[0, 1])
    pred = int(prob >= threshold)
    return pred, prob, classify_risk_tier(prob)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict churn probability for a single customer.")
    parser.add_argument("--credit-score", type=int, default=650)
    parser.add_argument("--geography", type=str, choices=["France", "Germany", "Spain"], default="Germany")
    parser.add_argument("--gender", type=str, choices=["Male", "Female"], default="Female")
    parser.add_argument("--age", type=int, default=48)
    parser.add_argument("--tenure", type=int, default=3)
    parser.add_argument("--balance", type=float, default=125000.0)
    parser.add_argument("--products", type=int, choices=[1, 2, 3, 4], default=1)
    parser.add_argument("--has-card", type=int, choices=[0, 1], default=1)
    parser.add_argument("--active", type=int, choices=[0, 1], default=0)
    parser.add_argument("--salary", type=float, default=95000.0)
    parser.add_argument("--threshold", type=float, default=0.50, help="Decision threshold (default 0.50; F1-optimal 0.34)")
    parser.add_argument("--model", type=str, default="models/churn_model.joblib", help="Path to saved joblib pipeline")
    args = parser.parse_args()

    customer = {
        "CreditScore": args.credit_score,
        "Geography": args.geography,
        "Gender": args.gender,
        "Age": args.age,
        "Tenure": args.tenure,
        "Balance": args.balance,
        "NumOfProducts": args.products,
        "HasCrCard": args.has_card,
        "IsActiveMember": args.active,
        "EstimatedSalary": args.salary,
    }

    pred, prob, tier = predict_customer(customer, args.model, args.threshold)
    status = "LIKELY TO CHURN" if pred == 1 else "LIKELY TO STAY"
    print(f"\nPrediction        : {status}")
    print(f"Churn Probability : {prob * 100:.2f}%")
    print(f"Risk Tier         : {tier} (Threshold: {args.threshold:.2f})")


if __name__ == "__main__":
    main()
