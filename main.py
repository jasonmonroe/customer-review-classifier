import argparse
from typing import Optional, List
from pathlib import Path

from src import seeder
from src.config import DEFAULT_DATA_PATH, DEFAULT_MODEL_DIR, DEFAULT_MODEL_NAME, DATA_DIR


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Customer review classifier CLI")
    p.add_argument("--seed", action="store_true", help="Run the seeder to generate synthetic data into data/seeder_data.csv")
    p.add_argument("--seed-value", type=int, default=None, help="Optional integer seed for RNG when seeding")
    p.add_argument("--eda", action="store_true", help="Run exploratory data analysis (prints overview) on the data file")
    p.add_argument("--data", type=str, default=DEFAULT_DATA_PATH, help="Path to CSV data file (default: data/source_data.csv)")
    p.add_argument("--test-size", type=float, default=0.2, help="Test set fraction for train/test split")
    p.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR, help="Directory to save trained model")
    p.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="Filename for saved model")
    return p


def validate_data_path(path: str) -> Path:
    p = Path(path).resolve()
    data_dir_resolved = Path(DATA_DIR).resolve()
    # Ensure the provided path is inside the project's data directory
    try:
        p.relative_to(data_dir_resolved)
    except Exception:
        raise ValueError(f"Data path must be inside the data directory: {data_dir_resolved}")
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    # Handle seeder action first
    if args.seed:
        seeder.run(seed=args.seed_value)
        print(f"Seeder written to: {Path(DATA_DIR)/'seeder_data.csv'}")
        # If the user only wanted to seed, exit now to avoid heavy imports
        if not args.eda:
            return 0

    # Validate and load data
    try:
        data_path = validate_data_path(args.data)
    except Exception as e:
        print(f"Error with data path: {e}")
        return 2

    # Lazy imports for heavy modules so --seed can work in minimal env
    from src.pre_processing import load_data, split_dataset

    df = load_data(str(data_path))

    if args.eda:
        from src.eda import print_basic_overview, generate_charts

        print_basic_overview(df)
        # attempt to generate charts but handle missing deps
        try:
            outputs = generate_charts(df)
            print("Generated charts:")
            for k, v in outputs.items():
                print(f" - {k}: {v}")
        except Exception as e:
            print(f"Could not generate charts: {e}")
        return 0

    # Default behaviour: train and evaluate on provided data
    from src.modeling import evaluate, save_model, train_model

    train_df, test_df = split_dataset(df, test_size=args.test_size, random_state=args.seed_value or 42)
    print(f"Loaded {len(train_df)} training samples and {len(test_df)} test samples.")
    model = train_model(train_df)
    metrics = evaluate(model, test_df)
    print(metrics["report"])
    print(f"accuracy={metrics['accuracy']:.4f}")

    out_path = save_model(model, model_dir=args.model_dir, model_name=args.model_name)
    print(f"Saved model to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
