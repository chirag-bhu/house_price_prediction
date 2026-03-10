from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_utils import load_or_create_data


DATA_PATH = Path("data/housing_data.csv")
MODEL_PATH = Path("models/house_price_model.joblib")
TARGET = "price"



def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )


def evaluate(y_true, y_pred) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def main() -> None:
    df = load_or_create_data(DATA_PATH)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    numeric_features = ["size_sqft", "bedrooms", "bathrooms", "age_years", "distance_to_city_km"]
    categorical_features = ["has_garage", "neighborhood"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor(numeric_features, categorical_features)

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=42),
    }

    best_name = None
    best_score = float("inf")
    best_pipeline = None

    print("Training models...")
    for name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        metrics = evaluate(y_test, preds)

        print(f"\\n{name} results:")
        print(f"  RMSE: {metrics['RMSE']:.2f}")
        print(f"  MAE : {metrics['MAE']:.2f}")
        print(f"  R2  : {metrics['R2']:.4f}")

        if metrics["RMSE"] < best_score:
            best_score = metrics["RMSE"]
            best_name = name
            best_pipeline = pipeline

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    print(f"\\nBest model: {best_name}")
    print(f"Saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
