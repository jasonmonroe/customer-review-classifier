import argparse

from src.config import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_MODEL_NAME,
)
from src.data_loader import load_reviews_csv, split_dataset
from src.eda import print_basic_overview
from src.modeling import evaluate, save_model, train_model
from src.seeder import set_seed


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Customer review sentiment classifier")
    p.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to source CSV")
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Directory to store the trained model")
    p.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="Model file name")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--test-size", type=float, default=0.2, help="Test split ratio")
    p.add_argument("--eda", action="store_true", help="Print a quick dataset overview and exit")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    set_seed(args.seed)

    df = load_reviews_csv(args.data)

    if args.eda:
        print_basic_overview(df)
        return

    train_df, test_df = split_dataset(df, test_size=args.test_size, random_state=args.seed)

    model = train_model(train_df)
    metrics = evaluate(model, test_df)
    print(metrics["report"])
    print(f"accuracy={metrics['accuracy']:.4f}")

    out_path = save_model(model, model_dir=args.model_dir, model_name=args.model_name)
    print(f"Saved model to: {out_path}")


if __name__ == "__main__":
    main()

