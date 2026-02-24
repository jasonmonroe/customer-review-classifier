# src/data_loader.py

from __future__ import annotations

import re

import pandas as pd

from src.config import COLUMNS
from src.utils import first_existing_column

_whitespace_re = re.compile(r"\s+")
_non_word_re = re.compile(r"[^\w\s]+")


def clean_text(s: str) -> str:
    s = str(s).strip().lower()
    s = _non_word_re.sub(" ", s)
    s = _whitespace_re.sub(" ", s).strip()
    return s


def get_text_and_labels(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    text_col = first_existing_column(df.columns, COLUMNS.text)
    label_col = first_existing_column(df.columns, COLUMNS.label)
    if text_col is None or label_col is None:
        raise ValueError("Dataset missing required text/label columns.")

    X = df[text_col].fillna("").map(clean_text)
    y = df[label_col].astype(str).str.strip()

    # Drop rows with empty labels
    mask = y.ne("") & y.notna()
    return X[mask], y[mask]