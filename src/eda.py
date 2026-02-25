# src/eda.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional

from src.utils import ensure_dir
from src.config import DATA_DIR


def print_basic_overview(df: pd.DataFrame) -> None:
    """Prints a basic overview of the dataframe."""
    print("Dataframe shape:", df.shape)
    print("Dataframe head:")
    print(df.head())


def plot_label_distribution(df: pd.DataFrame, label_col: Optional[str] = None, ax=None):
    if label_col is None:
        # try to infer label column
        candidates = ("sentiment", "label", "target", "polarity")
        for c in candidates:
            if c in df.columns:
                label_col = c
                break
    if label_col is None:
        raise ValueError("No label column found for plotting label distribution")

    counts = df[label_col].fillna("(missing)").astype(str).value_counts()
    if ax is None:
        fig, ax = plt.subplots()
        counts.plot(kind="bar", ax=ax)
        ax.set_title("Label distribution")
        ax.set_xlabel("label")
        ax.set_ylabel("count")
        return fig
    else:
        counts.plot(kind="bar", ax=ax)
        ax.set_title("Label distribution")
        ax.set_xlabel("label")
        ax.set_ylabel("count")
        return None


def plot_text_length_histogram(df: pd.DataFrame, text_col: Optional[str] = None, ax=None):
    if text_col is None:
        candidates = ("review", "review_text", "text", "comment")
        for c in candidates:
            if c in df.columns:
                text_col = c
                break
    if text_col is None:
        raise ValueError("No text column found for plotting text length histogram")

    lengths = df[text_col].fillna("").astype(str).map(len)
    if ax is None:
        fig, ax = plt.subplots()
        sns.histplot(lengths, bins=20, ax=ax)
        ax.set_title("Review length distribution")
        ax.set_xlabel("length (chars)")
        return fig
    else:
        sns.histplot(lengths, bins=20, ax=ax)
        ax.set_title("Review length distribution")
        ax.set_xlabel("length (chars)")
        return None


def generate_charts(df: pd.DataFrame, out_dir: Optional[str] = None) -> dict:
    """Generate and save basic EDA charts. Returns a dict with output paths."""
    if out_dir is None:
        out_dir = Path(DATA_DIR) / "eda"
    out_dir = ensure_dir(out_dir)

    outputs = {}

    # Label distribution
    try:
        fig1 = plot_label_distribution(df)
        p1 = Path(out_dir) / "label_distribution.png"
        fig1.savefig(p1, bbox_inches="tight")
        plt.close(fig1)
        outputs["label_distribution"] = str(p1)
    except Exception as e:
        outputs["label_distribution"] = f"error: {e}"

    # Text length histogram
    try:
        fig2 = plot_text_length_histogram(df)
        p2 = Path(out_dir) / "text_length_histogram.png"
        fig2.savefig(p2, bbox_inches="tight")
        plt.close(fig2)
        outputs["text_length_histogram"] = str(p2)
    except Exception as e:
        outputs["text_length_histogram"] = f"error: {e}"

    return outputs
