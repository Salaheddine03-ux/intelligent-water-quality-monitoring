from pathlib import Path

import pandas as pd
import numpy as np

# Original features
BASE_FEATURES = [
    "temperature",
    "ph",
    "salinity",
    "turbidity",
    "do_mg_l"
]

# Additional numerical features
NEW_FEATURES = [
    "month_sin",
    "month_cos",
    "temperature_salinity",
    "do_temperature",
    "log_turbidity"
]

NUMERIC_FEATURES = BASE_FEATURES + NEW_FEATURES

CATEGORICAL_FEATURES = ["station"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# Feature engineering function
def create_features(df):

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    # 1. Seasonal features
    month = df["date"].dt.month

    df["month_sin"] = np.sin(
        2 * np.pi * (month - 1) / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * (month - 1) / 12
    )

    # 2. Interaction features
    df["temperature_salinity"] = (
        df["temperature"] * df["salinity"]
    )

    df["do_temperature"] = (
        df["do_mg_l"] * df["temperature"]
    )

    # 3. Logarithmic transformation
    df["log_turbidity"] = np.log1p(
        df["turbidity"]
    )

    return df


if __name__ == "__main__":

    input_dir = Path("data/splits_15")

    output_dir = Path("data/splits_engineered")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Test dataset remains untouched
    datasets = [
        "train_full",
        "train_recent",
        "validation"
    ]

    for name in datasets:

        df = pd.read_csv(
            input_dir / f"{name}.csv"
        )

        engineered = create_features(df)

        assert len(engineered) == len(df)

        assert engineered[FEATURES].notna().all().all()

        assert np.isfinite(
            engineered[NUMERIC_FEATURES].to_numpy()
        ).all()

        engineered.to_csv(
            output_dir / f"{name}.csv",
            index=False
        )

        print(f"\n=== {name.upper()} ===")

        print("Original shape:", df.shape)

        print("New shape:", engineered.shape)

        print("Numerical features:", len(NUMERIC_FEATURES))

        print("Categorical features:", len(CATEGORICAL_FEATURES))

        print(
            "Missing values:",
            engineered[FEATURES].isna().sum().sum()
        )

        print(
            engineered[NEW_FEATURES]
            .head()
            .to_string(index=False)
        )

    print("\nFeature engineering completed successfully.")