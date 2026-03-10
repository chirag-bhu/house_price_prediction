import numpy as np
import pandas as pd
from pathlib import Path


DEFAULT_DATA_PATH = Path("data/housing_data.csv")


def generate_synthetic_housing_data(
    output_path: Path = DEFAULT_DATA_PATH,
    n_samples: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    neighborhoods = np.array(["urban", "suburban", "rural"])

    size_sqft = rng.integers(600, 4500, size=n_samples)
    bedrooms = rng.integers(1, 6, size=n_samples)
    bathrooms = rng.integers(1, 5, size=n_samples)
    age_years = rng.integers(0, 50, size=n_samples)
    distance_to_city_km = rng.uniform(1, 40, size=n_samples).round(2)
    has_garage = rng.choice(["yes", "no"], size=n_samples, p=[0.7, 0.3])
    neighborhood = rng.choice(neighborhoods, size=n_samples, p=[0.4, 0.4, 0.2])

    base_price = (
        size_sqft * 180
        + bedrooms * 12_000
        + bathrooms * 15_000
        - age_years * 900
        - distance_to_city_km * 1_200
    )

    garage_bonus = np.where(has_garage == "yes", 18_000, 0)
    neighborhood_bonus = np.select(
        [neighborhood == "urban", neighborhood == "suburban", neighborhood == "rural"],
        [35_000, 20_000, -10_000],
        default=0,
    )
    noise = rng.normal(0, 25_000, size=n_samples)

    price = (base_price + garage_bonus + neighborhood_bonus + noise).round(2)

    df = pd.DataFrame(
        {
            "size_sqft": size_sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age_years,
            "distance_to_city_km": distance_to_city_km,
            "has_garage": has_garage,
            "neighborhood": neighborhood,
            "price": price,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def load_or_create_data(path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return generate_synthetic_housing_data(path)
