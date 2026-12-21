"""Data loading and preprocessing pipeline for Customer Churn Prediction."""

from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_COLS = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

NUM_COLS = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

CAT_COLS = ["Geography", "Gender"]
TARGET_COL = "Exited"


def load_churn_dataset(filepath: str | Path) -> pd.DataFrame:
    """Load Churn_Modelling.csv and drop non-predictive identifier columns."""
    df = pd.read_csv(filepath)
    required = set(FEATURE_COLS + [TARGET_COL])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df.dropna(subset=FEATURE_COLS + [TARGET_COL]).reset_index(drop=True)


def build_preprocessor() -> ColumnTransformer:
    """Standardize numeric features and one-hot encode categorical demographics."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_COLS),
        ]
    )
