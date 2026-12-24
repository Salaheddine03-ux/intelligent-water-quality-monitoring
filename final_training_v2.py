from pathlib import Path
import json

import pandas as pd
import numpy as np
import joblib
import sklearn
import catboost

from catboost import CatBoostRegressor

from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from feature_engineering import (
    NUMERIC_FEATURES,
    create_features
)

FEATURES = NUMERIC_FEATURES + ["station"]

CONFIG = {
    "nitrate": {
        "scenario": "full",
        "params": {
            "iterations": 150,
            "depth": 4,
            "learning_rate": 0.05
        }
    },
    "tin": {
        "scenario": "recent",
        "params": {
            "iterations": 150,
            "depth": 6,
            "learning_rate": 0.02,
            "l2_leaf_reg": 1,
            "random_strength": 0.5
        }
    },
    "orthophosphate": {
        "scenario": "recent",
        "params": {
            "iterations": 100,
            "depth": 6,
            "learning_rate": 0.03,
            "l2_leaf_reg": 5,
            "random_strength": 1
        }
    }
}

# Output directories

model_dir = Path("models/final_v2")
metrics_dir = Path("outputs/metrics")

model_dir.mkdir(parents=True, exist_ok=True)
metrics_dir.mkdir(parents=True, exist_ok=True)

# Load validation and test

validation = pd.read_csv(
    "data/splits_engineered/validation.csv"
)

test = create_features(
    pd.read_csv("data/splits_15/test.csv")
)

results = []

predictions_df = test[["station", "date"]].copy()

model_info = {
    "algorithm": "CatBoostRegressor",
    "target_transformation": "log1p",
    "features": FEATURES,
    "targets": list(CONFIG.keys()),
    "unit": "mg/L",
    "stations": sorted(test["station"].unique().tolist()),
    "versions": {
        "catboost": catboost.__version__,
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__
    },
    "models": {}
}

# Train final models

for target, config in CONFIG.items():

    print(f"\n=== FINAL TRAINING: {target.upper()} ===")

    scenario = config["scenario"]

    train = pd.read_csv(
        f"data/splits_engineered/train_{scenario}.csv"
    )

    train = pd.concat(
        [train, validation],
        ignore_index=True
    )

    train = train.sort_values(
        ["date", "station"]
    )

    model = TransformedTargetRegressor(
        regressor=CatBoostRegressor(
            **config["params"],
            cat_features=("station",),
            loss_function="RMSE",
            random_seed=42,
            thread_count=4 if target == "nitrate" else 2,
            verbose=False,
            allow_writing_files=False
        ),
        func=np.log1p,
        inverse_func=np.expm1
    )

    model.fit(
        train[FEATURES],
        train[target]
    )

    predictions = np.maximum(
        model.predict(test[FEATURES]),
        0
    )

    # Baseline model

    baseline = DummyRegressor(strategy="mean")

    baseline.fit(
        train[FEATURES],
        train[target]
    )

    baseline_predictions = baseline.predict(
        test[FEATURES]
    )

    # Evaluation

    mae = mean_absolute_error(
        test[target], predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            test[target], predictions
        )
    )

    r2 = r2_score(
        test[target], predictions
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(
            test[target],
            baseline_predictions
        )
    )

    improvement = (
        1 - rmse / baseline_rmse
    ) * 100

    # Save model

    model_path = model_dir / f"{target}.joblib"

    joblib.dump(model, model_path)

    size_kb = model_path.stat().st_size / 1024

    results.append({
        "target": target,
        "training_observations": len(train),
        "test_observations": len(test),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "baseline_rmse": baseline_rmse,
        "rmse_improvement_pct": improvement,
        "model_size_kb": size_kb
    })

    predictions_df[f"{target}_actual"] = test[target]

    predictions_df[f"{target}_estimated"] = predictions

    model_info["models"][target] = {
        "file": model_path.name,
        "parameters": config["params"],
        "training_start": str(train["date"].min()),
        "training_end": str(train["date"].max()),
        "training_observations": len(train),
        "test_r2": float(r2),
        "test_rmse": float(rmse)
    }

    print("Training observations:", len(train))
    print("Test observations:", len(test))
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Baseline RMSE:", baseline_rmse)
    print("Improvement (%):", improvement)
    print("Model size (KiB):", size_kb)

# Save results

results_df = pd.DataFrame(results)

results_df.to_csv(
    metrics_dir / "final_test_results_v2.csv",
    index=False
)

predictions_df.to_csv(
    metrics_dir / "test_predictions_v2.csv",
    index=False
)

with open(
    model_dir / "model_info.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        model_info,
        f,
        indent=4
    )

print("\n=== FINAL TEST RESULTS V2 ===")

print(results_df.to_string(index=False))

print(
    "\nTotal model size (KiB):",
    results_df["model_size_kb"].sum()
)

print("\nFinal training completed.")