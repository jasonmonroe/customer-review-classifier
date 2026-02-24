# src/modeling.py

from pathlib import Path

import pandas as pd

from src.config import COLUMNS
from src.utils import first_existing_column
from joblib import dump, load
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

from src.pre_processing import get_text_and_labels
from src.utils import ensure_dir


def print_basic_overview(df: pd.DataFrame) -> None:
    text_col = first_existing_column(df.columns, COLUMNS.text)
    label_col = first_existing_column(df.columns, COLUMNS.label)

    print("=== Dataset Overview ===")
    print(f"rows={len(df):,}, cols={len(df.columns)}")
    print("columns:", list(df.columns))

    if label_col:
        print("\n=== Label distribution ===")
        print(df[label_col].astype(str).str.strip().value_counts(dropna=False))

    if text_col:
        lengths = df[text_col].fillna("").astype(str).map(len)
        print("\n=== Text length (chars) ===")
        print(lengths.describe())


def build_model() -> Pipeline:
    # Strong baseline for sentiment text classification
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95)),
            ("clf", LogisticRegression(max_iter=2000, n_jobs=1)),
        ]
    )


def train_model(train_df: pd.DataFrame) -> Pipeline:
    X_train, y_train = get_text_and_labels(train_df)
    model = build_model()
    model.fit(X_train, y_train)
    return model


def evaluate(model: Pipeline, test_df: pd.DataFrame) -> dict:
    X_test, y_test = get_text_and_labels(test_df)
    preds = model.predict(X_test)

    report = classification_report(y_test, preds, digits=4)
    acc = accuracy_score(y_test, preds)

    return {"accuracy": acc, "report": report}


def save_model(model: Pipeline, model_dir: str, model_name: str) -> str:
    out_dir = ensure_dir(model_dir)
    out_path = out_dir / model_name
    dump(model, out_path)
    return str(out_path)


def load_model(path: str | Path) -> Pipeline:
    return load(path)