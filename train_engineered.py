from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.compose import (
    ColumnTransformer,
    TransformedTargetRegressor
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from feature_engineering import (
    BASE_FEATURES,
    NUMERIC_FEATURES
)

# 1. Feature configurations
configurations = {
    "baseline": BASE_FEATURES,

    "seasonal": BASE_FEATURES + [
        "month_sin",
        "month_cos"
    ],

    "numeric_engineered": NUMERIC_FEATURES,

    "all_features": NUMERIC_FEATURES + [
        "station"
    ]
}

# 2. Load datasets
datasets = {
    "full": pd.read_csv(
        "data/splits_engineered/train_full.csv"
    ),

    "recent": pd.read_csv(
        "data/splits_engineered/train_recent.csv"
    )
}

validation = pd.read_csv(
    "data/splits_engineered/validation.csv"
)

targets = [
    "nitrate",
    "tin",
    "orthophosphate"
]

# 3. Output directories
model_dir = Path("models/engineered")
metrics_dir = Path("outputs/metrics")

model_dir.mkdir(parents=True, exist_ok=True)
metrics_dir.mkdir(parents=True, exist_ok=True)

results = []

# 4. Train and evaluate
for scenario, train in datasets.items():

    for target in targets:

        for config, features in configurations.items():

            print(
                f"Training: {scenario} | "
                f"{target} | {config}"
            )

            numerical = [
                f for f in features
                if f != "station"
            ]

            transformers = [
                (
                    "numeric",
                    "passthrough",
                    numerical
                )
            ]

            # Encode station when included
            if "station" in features:

                transformers.append((
                    "station",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    ),
                    ["station"]
                ))

            preprocessor = ColumnTransformer(
                transformers=transformers
            )

            regressor = TransformedTargetRegressor(
                regressor=GradientBoostingRegressor(
                    n_estimators=100,
                    max_depth=3,
                    learning_rate=0.1,
                    random_state=42
                ),
                func=np.log1p,
                inverse_func=np.expm1
            )

            model = Pipeline([
                ("preprocessing", preprocessor),
                ("regressor", regressor)
            ])

            model.fit(
                train[features],
                train[target]
            )

            predictions = np.maximum(
                model.predict(
                    validation[features]
                ),
                0
            )

            mae = mean_absolute_error(
                validation[target],
                predictions
            )

            rmse = np.sqrt(
                mean_squared_error(
                    validation[target],
                    predictions
                )
            )

            r2 = r2_score(
                validation[target],
                predictions
            )

            model_path = model_dir / (
                f"{scenario}_{target}_{config}.joblib"
            )

            joblib.dump(model, model_path)

            results.append({
                "scenario": scenario,
                "target": target,
                "configuration": config,
                "features_count": len(features),
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "model_size_kb":
                    model_path.stat().st_size / 1024,
                "model_path": str(model_path)
            })

# 5. Save results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    ["target", "rmse"]
)

results_df.to_csv(
    metrics_dir / "engineered_results.csv",
    index=False
)

# 6. Display results
columns = [
    "scenario",
    "configuration",
    "mae",
    "rmse",
    "r2",
    "model_size_kb"
]

for target in targets:

    print(f"\n=== {target.upper()} ===")

    subset = results_df[
        results_df["target"] == target
    ]

    print(
        subset[columns].to_string(index=False)
    )

print("\nTotal experiments:", len(results_df))

print("\nFeature engineering training completed.")