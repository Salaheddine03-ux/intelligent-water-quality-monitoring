from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import time

from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from sklearn.compose import (
    ColumnTransformer,
    TransformedTargetRegressor
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from feature_engineering import NUMERIC_FEATURES

# 1. Configuration

FEATURES = NUMERIC_FEATURES + ["station"]

TARGETS = {
    "nitrate": "full",
    "tin": "recent",
    "orthophosphate": "recent"
}

model_dir = Path("models/boosting")
metrics_dir = Path("outputs/metrics")

model_dir.mkdir(parents=True, exist_ok=True)
metrics_dir.mkdir(parents=True, exist_ok=True)

validation = pd.read_csv(
    "data/splits_engineered/validation.csv"
)

results = []


# 2. XGBoost

def create_xgboost():

    preprocessor = ColumnTransformer([
        (
            "numeric",
            "passthrough",
            NUMERIC_FEATURES
        ),
        (
            "station",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            ["station"]
        )
    ])

    regressor = TransformedTargetRegressor(
        regressor=XGBRegressor(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=4
        ),
        func=np.log1p,
        inverse_func=np.expm1
    )

    return Pipeline([
        ("preprocessing", preprocessor),
        ("regressor", regressor)
    ])


# 3. CatBoost

def create_catboost():

    return CatBoostRegressor(
        iterations=150,
        depth=4,
        learning_rate=0.05,
        loss_function="RMSE",
        cat_features=["station"],
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False
    )


# 4. Train and evaluate

for target, scenario in TARGETS.items():

    train = pd.read_csv(
        f"data/splits_engineered/train_{scenario}.csv"
    )

    X_train = train[FEATURES]
    y_train = train[target]

    X_val = validation[FEATURES]
    y_val = validation[target]

    for model_name in ["xgboost", "catboost"]:

        print(
            f"\nTraining: {target} | {model_name}"
        )

        start = time.perf_counter()

        if model_name == "xgboost":

            model = create_xgboost()

            model.fit(X_train, y_train)

            predictions = model.predict(X_val)

        else:

            model = create_catboost()

            model.fit(
                X_train,
                np.log1p(y_train)
            )

            predictions = np.expm1(
                model.predict(X_val)
            )

        training_time = time.perf_counter() - start

        predictions = np.maximum(predictions, 0)

        mae = mean_absolute_error(
            y_val, predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_val, predictions)
        )

        r2 = r2_score(y_val, predictions)

        model_path = model_dir / (
            f"{target}_{model_name}.joblib"
        )

        joblib.dump(model, model_path)

        size_kb = model_path.stat().st_size / 1024

        results.append({
            "target": target,
            "scenario": scenario,
            "model": model_name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "training_time_s": training_time,
            "model_size_kb": size_kb,
            "model_path": str(model_path)
        })

        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2:", r2)
        print("Size (KiB):", size_kb)


# 5. Save results

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    ["target", "rmse"]
)

results_df.to_csv(
    metrics_dir / "boosting_results.csv",
    index=False
)

print("\n=== BOOSTING COMPARISON ===")

print(
    results_df.drop(
        columns=["model_path"]
    ).to_string(index=False)
)

print("\nTotal experiments:", len(results_df))

print("\nBoosting comparison completed.")