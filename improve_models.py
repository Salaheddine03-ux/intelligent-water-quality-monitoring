from pathlib import Path
from time import perf_counter

import pandas as pd
import numpy as np
import joblib

from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Features and targets
features = [
    "temperature",
    "ph",
    "salinity",
    "turbidity",
    "do_mg_l"
]

targets = [
    "nitrate",
    "tin",
    "orthophosphate"
]

# 2. Load datasets
datasets = {
    "full": pd.read_csv("data/splits/train_full.csv"),
    "recent": pd.read_csv("data/splits/train_recent.csv")
}

validation = pd.read_csv("data/splits/validation.csv")

X_val = validation[features]

# 3. Define models
model_factories = {
    "linear": lambda: LinearRegression(),

    "ridge": lambda: make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    ),

    "random_forest": lambda: RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    ),

    "gradient_boosting": lambda: GradientBoostingRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        random_state=42
    )
}

# 4. Output directories
model_dir = Path("models/improved")
metrics_dir = Path("outputs/metrics")

model_dir.mkdir(parents=True, exist_ok=True)
metrics_dir.mkdir(parents=True, exist_ok=True)

results = []

# 5. Train models with log-transformed targets
for scenario, train in datasets.items():

    X_train = train[features]

    for target in targets:

        y_train = train[target]
        y_val = validation[target]

        for model_name, factory in model_factories.items():

            print(
                f"\nTraining: {scenario} | "
                f"{target} | {model_name} | log"
            )

            # Apply log transformation to the target
            model = TransformedTargetRegressor(
                regressor=factory(),
                func=np.log1p,
                inverse_func=np.expm1
            )

            start = perf_counter()

            model.fit(X_train, y_train)

            training_time = perf_counter() - start

            # Predictions in original units (mg/L)
            predictions = model.predict(X_val)

            predictions = np.maximum(predictions, 0)

            # Evaluation
            mae = mean_absolute_error(y_val, predictions)

            rmse = np.sqrt(
                mean_squared_error(y_val, predictions)
            )

            r2 = r2_score(y_val, predictions)

            # Save model
            model_path = model_dir / (
                f"{scenario}_{target}_{model_name}_log.joblib"
            )

            joblib.dump(model, model_path)

            size_kb = model_path.stat().st_size / 1024

            results.append({
                "scenario": scenario,
                "target": target,
                "model": model_name,
                "transformation": "log1p",
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "training_time_s": training_time,
                "model_size_kb": size_kb
            })

            print(f"MAE: {mae:.6f}")
            print(f"RMSE: {rmse:.6f}")
            print(f"R2: {r2:.4f}")
            print(f"Model size: {size_kb:.2f} KB")

# 6. Save improved results
improved = pd.DataFrame(results)

improved.to_csv(
    metrics_dir / "improved_results.csv",
    index=False
)

# 7. Load original results
original = pd.read_csv(
    metrics_dir / "validation_results.csv"
)

original["transformation"] = "none"

# 8. Combine both experiments
combined = pd.concat(
    [original, improved],
    ignore_index=True
)

combined = combined.sort_values(
    ["target", "rmse"]
)

combined.to_csv(
    metrics_dir / "combined_results.csv",
    index=False
)

# 9. Compare each target
for target in targets:

    print(f"\n=== TOP 5 MODELS: {target.upper()} ===")

    subset = combined[
        combined["target"] == target
    ].head(5)

    print(subset[
        [
            "scenario",
            "model",
            "transformation",
            "mae",
            "rmse",
            "r2",
            "model_size_kb"
        ]
    ].to_string(index=False))

# 10. Display best models
print("\n=== BEST OVERALL MODELS ===")

best = combined.loc[
    combined.groupby("target")["rmse"].idxmin()
]

print(best.to_string(index=False))

print("\nModel improvement completed successfully.")