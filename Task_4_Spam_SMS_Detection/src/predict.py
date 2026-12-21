"""CLI inference script for classifying SMS messages as Spam or Legitimate (Ham)."""

import argparse
from pathlib import Path
import joblib

from preprocess import preprocess_sms


def predict_sms(message: str, model_path: str | Path = "models/spam_model.joblib", threshold: float = 0.50):
    pipeline = joblib.load(model_path)
    cleaned = preprocess_sms(message)
    prob = float(pipeline.predict_proba([cleaned])[0, 1])
    is_spam = prob >= threshold
    label = "SPAM" if is_spam else "LEGITIMATE (HAM)"
    return label, prob


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify an SMS message as Spam or Legitimate (Ham).")
    parser.add_argument("--message", type=str, required=True, help="SMS text message to classify")
    parser.add_argument("--threshold", type=float, default=0.50, help="Spam probability threshold (default: 0.50)")
    parser.add_argument("--model", type=str, default="models/spam_model.joblib", help="Path to saved joblib pipeline")
    args = parser.parse_args()

    label, prob = predict_sms(args.message, args.model, args.threshold)
    print(f"\nPrediction       : {label}")
    print(f"Spam Probability : {prob * 100:.2f}%")
    print(f"Ham Probability  : {(1.0 - prob) * 100:.2f}%")


if __name__ == "__main__":
    main()
