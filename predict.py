import argparse
from pathlib import Path

import joblib
import pandas as pd


DEFAULT_MODEL_PATH = Path("models/house_price_model.joblib")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict house prices from CSV input.")
    parser.add_argument("--input", required=True, help="Path to input CSV with house features.")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to saved model file.",
    )
    parser.add_argument(
        "--output",
        default="data/predictions.csv",
        help="Path to write predictions CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_path = Path(args.model)
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Run train.py first."
        )

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    model = joblib.load(model_path)
    input_df = pd.read_csv(input_path)

    predictions = model.predict(input_df)

    result_df = input_df.copy()
    result_df["predicted_price"] = predictions.round(2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)

    print(f"Predictions saved to: {output_path}")
    print(result_df.head())


if __name__ == "__main__":
    main()
