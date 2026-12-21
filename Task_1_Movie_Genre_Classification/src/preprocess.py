"""Data loading and text preprocessing utilities for IMDb Movie Genre Classification."""

import re
from pathlib import Path
import pandas as pd


def load_labeled_dataset(filepath: str | Path) -> pd.DataFrame:
    """Load `train_data.txt` or `test_data_solution.txt` (ID ::: TITLE ::: GENRE ::: DESCRIPTION)."""
    rows = []
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split(" ::: ")
            if len(parts) == 4:
                rows.append(parts)
    df = pd.DataFrame(rows, columns=["id", "title", "genre", "description"])
    return df.dropna(subset=["genre", "description"]).reset_index(drop=True)


def load_test_dataset(filepath: str | Path) -> pd.DataFrame:
    """Load unlabeled `test_data.txt` (ID ::: TITLE ::: DESCRIPTION)."""
    rows = []
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split(" ::: ")
            if len(parts) == 3:
                rows.append(parts)
    df = pd.DataFrame(rows, columns=["id", "title", "description"])
    return df.dropna(subset=["description"]).reset_index(drop=True)


def clean_text(text: str) -> str:
    """Lowercase and normalize raw plot text."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_feature_text(df: pd.DataFrame) -> pd.Series:
    """Combine movie title and plot description for richer TF-IDF signal."""
    return (df["title"].fillna("") + " " + df["description"].fillna("")).str.lower()
