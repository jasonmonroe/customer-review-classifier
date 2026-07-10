# src/modeling.py

from pathlib import Path

import pandas as pd

from src.config import COLUMNS
from joblib import dump, load
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

from src.pre_processing import get_text_and_labels
from src.utils import ensure_dir


def build_model() -> Pipeline:
    # Strong baseline for sentiment text classification
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95)),
            ("clf", LogisticRegression(max_iter=2000)),
        ]
    )


def train_model(train_df: pd.DataFrame) -> Pipeline:
    x_train, y_train = get_text_and_labels(train_df)
    model = build_model()
    model.fit(x_train, y_train)
    return model


def evaluate(model: Pipeline, test_df: pd.DataFrame) -> dict:
    x_test, y_test = get_text_and_labels(test_df)
    predictions = model.predict(x_test)

    report = classification_report(y_test, predictions, digits=4)
    acc = accuracy_score(y_test, predictions)

    return {"accuracy": acc, "report": report}


def save_model(model: Pipeline, model_dir: str, model_name: str) -> str:
    out_dir = ensure_dir(model_dir)
    out_path = out_dir / model_name
    dump(model, out_path)

    return str(out_path)


def load_model(path: str) -> Pipeline:
    return load(path)
