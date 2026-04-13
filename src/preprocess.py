from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.config import TEXT_COL


def load_data(file_path: str | Path) -> pd.DataFrame:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected CSV file, got: {path.suffix}")

    df = pd.read_csv(path, low_memory=False)

    if df.empty:
        raise ValueError("Dataset is empty.")

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    return df


def clean_text(text: str) -> str:
    text = str(text).lower().strip()
    text = text.replace("\\n", " ")
    text = re.sub(r"http\\S+|www\\S+", "", text)
    text = re.sub(r"[^a-zA-Z\\s]", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = [
        "ticket_subject",
        "ticket_description",
        "ticket_type",
        "ticket_priority",
        "ticket_status",
        "ticket_channel",
        "customer_satisfaction_rating",
        "time_to_resolution",
        "first_response_time",
    ]

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()

    df["ticket_subject"] = df["ticket_subject"].fillna("").astype(str)
    df["ticket_description"] = df["ticket_description"].fillna("").astype(str)

    # Main NLP text field
    df[TEXT_COL] = df["ticket_description"].astype(str).str.strip()
    df[TEXT_COL] = df[TEXT_COL].apply(clean_text)

    # Clean categorical columns
    for col in ["ticket_type", "ticket_priority", "ticket_status", "ticket_channel"]:
        df[col] = (
            df[col]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
        )

    # Numeric cleanup
    df["customer_satisfaction_rating"] = pd.to_numeric(
        df["customer_satisfaction_rating"], errors="coerce"
    )
    df["time_to_resolution"] = pd.to_numeric(
        df["time_to_resolution"], errors="coerce"
    )
    df["first_response_time"] = pd.to_numeric(
        df["first_response_time"], errors="coerce"
    )

    # Remove empty text rows
    df = df[df[TEXT_COL].str.len() > 0].copy()

    return df


def get_clean_dataframe(file_path: str | Path) -> pd.DataFrame:
    return clean_data(load_data(file_path))