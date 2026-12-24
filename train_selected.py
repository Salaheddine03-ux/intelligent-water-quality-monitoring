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
from sklearn.compose import TransformedTargetRegressor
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

# 2. Load selected datasets
datasets = {
    "full": pd.read_csv(
        "data/splits_15/train_full.csv"
    ),
    "recent": pd.read_csv(
        "data/splits_15/train_recent.csv"
    )
}

validation = pd.read_csv(
    "data/splits_15/validation.csv"
)

X_val = validation[features]

# 3. Define models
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
model_dir = Path("models/selected_15")
metrics_dir = Path("outputs/metrics")

model_dir.mkdir(parents=True, exist_ok=True)
metrics_dir.mkdir(parents=True, exist_ok=True)

results = []

# 5. Evaluation function
def evaluate(model, y_val):

    predictions = np.maximum(
        model.predict(X_val), 0
    )

    return {
        "mae": mean_absolute_error(
            y_val, predictions
        ),
        "rmse": np.sqrt(
            mean_squared_error(y_val, predictions)
        ),
        "r2": r2_score(y_val, predictions)
    }

# 6. Train models on 15 stations
for scenario, train in datasets.items():

    X_train = train[features]

    for target in targets:

        y_train = train[target]
        y_val = validation[target]

        for model_name, factory in model_factories.items():

            transformations = (
                ["none"] if model_name == "dummy"
                else ["none", "log1p"]
            )

            for transformation in transformations:

                model = factory()

                if transformation == "log1p":

                    model = TransformedTargetRegressor(
                        regressor=model,
                        func=np.log1p,
                        inverse_func=np.expm1
                    )

                print(
                    f"Training: {scenario} | "
                    f"{target} | {model_name} | "
                    f"{transformation}"
                )

                start = perf_counter()

                model.fit(X_train, y_train)

                training_time = perf_counter() - start

                metrics = evaluate(model, y_val)

                model_path = model_dir / (
                    f"{scenario}_{target}_"
                    f"{model_name}_{transformation}.joblib"
                )

                joblib.dump(model, model_path)

                results.append({
                    "stations": 15,
                    "scenario": scenario,
                    "target": target,
                    "model": model_name,
                    "transformation": transformation,
                    **metrics,
                    "training_time_s": training_time,
                    "model_size_kb":
                        model_path.stat().st_size / 1024,
                    "model_path": str(model_path)
                })

# 7. Evaluate existing 94-station models
# on exactly the same validation observations

original = pd.read_csv(
    metrics_dir / "combined_results.csv"
)

for _, row in original.iterrows():

    scenario = row["scenario"]
    target = row["target"]
    model_name = row["model"]
    transformation = row["transformation"]

    if transformation == "none":

        model_path = Path("models/candidates") / (
            f"{scenario}_{target}_{model_name}.joblib"
        )

    else:

        model_path = Path("models/improved") / (
            f"{scenario}_{target}_{model_name}_log.joblib"
        )

    model = joblib.load(model_path)

    metrics = evaluate(
        model,
        validation[target]
    )

    results.append({
        "stations": 94,
        "scenario": scenario,
        "target": target,
        "model": model_name,
        "transformation": transformation,
        **metrics,
        "training_time_s": row["training_time_s"],
        "model_size_kb":
            model_path.stat().st_size / 1024,
        "model_path": str(model_path)
    })

# 8. Save comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    ["target", "rmse"]
)

results_df.to_csv(
    metrics_dir / "station_comparison.csv",
    index=False
)

# 9. Display best models per target
columns = [
    "stations",
    "scenario",
    "model",
    "transformation",
    "mae",
    "rmse",
    "r2",
    "model_size_kb"
]

for target in targets:

    print(f"\n=== TOP 5: {target.upper()} ===")

    subset = results_df[
        results_df["target"] == target
    ].head(5)

    print(subset[columns].to_string(index=False))

# 10. Best model by station count and target
print("\n=== BEST MODELS BY STATION COUNT ===")

best = results_df.loc[
    results_df.groupby(
        ["stations", "target"]
    )["rmse"].idxmin()
]

print(
    best[
        ["target"] + columns
    ].to_string(index=False)
)

print("\nTotal evaluations:", len(results_df))

print("\nStation comparison completed successfully.")