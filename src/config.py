from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

SOURCE_DATA = str(DATA_DIR / "source_data.csv")
DEFAULT_DATA_PATH = SOURCE_DATA
DEFAULT_MODEL_DIR = str(MODELS_DIR)
DEFAULT_MODEL_NAME = "sentiment_model.joblib"
SECS_IN_MIN = 60
MSEC = 1000

@dataclass(frozen=True)
class ColumnCandidates:
    """
    The CSV might vary slightly depending on exports. We try these in order.
    """
    text: tuple[str, ...] = ("review", "review_text", "review text", "text", "comment", "customer_review")
    label: tuple[str, ...] = ("sentiment", "label", "target", "polarity", "overall_sentiment")
    product: tuple[str, ...] = ("product", "product_name", "product name", "item")
    rating: tuple[str, ...] = ("rating", "stars", "score")


COLUMNS = ColumnCandidates()