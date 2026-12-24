from pathlib import Path
from time import perf_counter

import pandas as pd
import numpy as np
import joblib

from sklearn.dummy import DummyRegressor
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

# 1. Define features and targets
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

# 3. Create model factories
model_factories = {
    "dummy": lambda: DummyRegressor(
        strategy="mean"
    ),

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
model_dir = Path("models/candidates")
metrics_dir = Path("outputs/metrics")

model_dir.mkdir(parents=True, exist_ok=True)
metrics_dir.mkdir(parents=True, exist_ok=True)

results = []

# 5. Train models
for scenario, train in datasets.items():

    X_train = train[features]

    for target in targets:

        y_train = train[target]
        y_val = validation[target]

        for model_name, factory in model_factories.items():

            model = factory()

            print(
                f"\nTraining: {scenario} | "
                f"{target} | {model_name}"
            )

            # Measure training time
            start = perf_counter()

            model.fit(X_train, y_train)

            training_time = perf_counter() - start

            # Validation predictions
            predictions = model.predict(X_val)

            # Nutrient concentrations cannot be negative
            predictions = np.maximum(predictions, 0)

            # Evaluation metrics
            mae = mean_absolute_error(y_val, predictions)

            rmse = np.sqrt(
                mean_squared_error(y_val, predictions)
            )

            r2 = r2_score(y_val, predictions)

            # Save model
            model_path = model_dir / (
                f"{scenario}_{target}_{model_name}.joblib"
            )

            joblib.dump(model, model_path)

            size_kb = model_path.stat().st_size / 1024

            # Store results
            results.append({
                "scenario": scenario,
                "target": target,
                "model": model_name,
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "training_time_s": training_time,
                "model_size_kb": size_kb
            })

            print(f"MAE: {mae:.6f}")
            print(f"RMSE: {rmse:.6f}")
            print(f"R2: {r2:.4f}")
            print(f"Training time: {training_time:.3f} s")
            print(f"Model size: {size_kb:.2f} KB")

# 6. Save validation results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    ["target", "rmse"]
)

results_df.to_csv(
    metrics_dir / "validation_results.csv",
    index=False
)

print("\n=== ALL VALIDATION RESULTS ===")
print(results_df.to_string(index=False))

# 7. Display best model per target
print("\n=== BEST MODEL PER TARGET ===")

best_models = results_df.loc[
    results_df.groupby("target")["rmse"].idxmin()
]

print(best_models.to_string(index=False))

print("\nTraining completed successfully.")