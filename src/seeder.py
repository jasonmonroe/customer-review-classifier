# src/seeder.py
import random
from pathlib import Path
import csv
from typing import Optional

from src.config import DATA_DIR
from src.utils import ensure_dir

SEEDER_FILE = Path(DATA_DIR) / "seeder_data.csv"


def set_seed(seed: int = 42) -> None:
    """Set the random seeds for reproducibility."""
    random.seed(seed)


def run(num_samples: int = 100, seed: Optional[int] = None) -> Path:
    """Generate a small synthetic dataset of labeled reviews and save to data/seeder_data.csv.

    The function is intentionally simple: it produces short templated reviews
    and labels ('positive'/'negative') to augment the sample dataset.

    Args:
        num_samples: number of synthetic rows to generate.
        seed: optional integer seed to make output deterministic.

    Returns:
        Path to the written CSV file.
    """
    if seed is not None:
        set_seed(seed)

    ensure_dir(SEEDER_FILE)

    positives = [
        "Great product, highly recommend",
        "Exceeded my expectations",
        "Five stars, I'll buy again",
        "Love it, excellent quality",
    ]
    negatives = [
        "Terrible, broke quickly",
        "Not worth the money",
        "Very disappointed",
        "One star, do not buy",
    ]

    rows = []
    for i in range(num_samples):
        if random.random() > 0.5:
            text = random.choice(positives)
            label = "positive"
        else:
            text = random.choice(negatives)
            label = "negative"
        rows.append({"review": text, "sentiment": label})

    # Write CSV
    out_path = SEEDER_FILE
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["review", "sentiment"])
        writer.writeheader()
        writer.writerows(rows)

    return out_path
