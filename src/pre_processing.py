# src/pre_processing.py

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import seeder
from src.config import COLUMNS, DEFAULT_DATA_PATH, DATA_DIR

# Regex patterns for text cleaning
_non_word_re = re.compile(r"\W+")
_whitespace_re = re.compile(r"\s+")

# File paths
SAMPLE_FILE = DEFAULT_DATA_PATH
SEEDER_FILE = str(DATA_DIR / "seeder_data.csv")
DATASET_FILE = str(DATA_DIR / "dataset.csv")


def load_data(path: str = SAMPLE_FILE, seed_data: bool = False) -> pd.DataFrame:
    """Loads data from a CSV file."""
    df = pd.read_csv(path)

    if seed_data:
        # Run the seeder to create the seeder data, then merge it.
        seeder.run()
        return merge_seeder_data(df)

    return df


def split_dataset(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Splits the dataframe into train and test sets."""
    return train_test_split(df, test_size=test_size, random_state=random_state)


def merge_seeder_data(df_sample: pd.DataFrame) -> pd.DataFrame:
    df_seeder = pd.read_csv(SEEDER_FILE)
    df_combined = pd.concat([df_sample, df_seeder]).drop_duplicates().reset_index(drop=True)
    df_combined.to_csv(DATASET_FILE, index=False)
    return df_combined


def clean_text(s: str) -> str:
    s = str(s).strip().lower()
    s = _non_word_re.sub(" ", s)
    s = _whitespace_re.sub(" ", s).strip()
    return s


def first_existing_column(columns: pd.Index, candidates: tuple[str, ...]) -> str | None:
    """Returns the first column name from candidates that exists in the dataframe."""
    for c in candidates:
        if c in columns:
            return c
    return None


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
