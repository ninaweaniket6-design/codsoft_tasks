"""Data loading, comma-spill repair, deduplication, and SMS text normalization."""

import re
from pathlib import Path
import pandas as pd


def load_sms_dataset(filepath: str | Path, deduplicate: bool = True) -> tuple[pd.DataFrame, int]:
    """Load Kaggle spam.csv (latin-1), repair comma-spilled rows, and optionally deduplicate."""
    df_raw = pd.read_csv(filepath, encoding="latin-1")
    label_col = df_raw.columns[0]
    text_cols = [c for c in df_raw.columns if c != label_col]

    def _merge_fragments(row) -> str:
        parts = [str(row[c]).strip() for c in text_cols if pd.notna(row[c]) and str(row[c]).strip() != ""]
        return ", ".join(parts)

    df = pd.DataFrame({
        "label": df_raw[label_col].astype(str).str.strip().str.lower(),
        "message": df_raw.apply(_merge_fragments, axis=1),
    })

    df = df[df["label"].isin(["ham", "spam"])].dropna(subset=["message"]).reset_index(drop=True)
    duplicates_removed = int(df.duplicated(subset=["label", "message"]).sum())
    if deduplicate:
        df = df.drop_duplicates(subset=["label", "message"]).reset_index(drop=True)

    df["target"] = (df["label"] == "spam").astype(int)
    return df, duplicates_removed


def preprocess_sms(text: str) -> str:
    """Normalize SMS text while preserving high-signal structural tokens (URLs, phones, currency, numbers)."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " tok_url ", text)
    text = re.sub(r"\b\d{5,}\b", " tok_phone ", text)
    text = re.sub(r"[£$€]", " tok_currency ", text)
    text = re.sub(r"\b\d+\b", " tok_num ", text)
    text = re.sub(r"[^a-z0-9_\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
