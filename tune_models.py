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
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    make_scorer
)

from feature_engineering import NUMERIC_FEATURES

# 1. Configuration
FEATURES = NUMERIC_FEATURES + ["station"]

TARGETS = {
    "nitrate": "full",
    "tin": "recent",
    "orthophosphate": "recent"
}

N_ITER = 30

model_dir = Path("models/tuned")
metrics_dir = Path("outputs/metrics")

model_dir.mkdir(parents=True, exist_ok=True)
metrics_dir.mkdir(parents=True, exist_ok=True)

validation = pd.read_csv(
    "data/splits_engineered/validation.csv"
)

# 2. Hyperparameter search space
param_distributions = {
    "regressor__regressor__n_estimators": [
        50, 100, 150, 200
    ],
    "regressor__regressor__max_depth": [
        2, 3, 4, 5
    ],
    "regressor__regressor__learning_rate": [
        0.01, 0.03, 0.05, 0.1
    ],
    "regressor__regressor__min_samples_leaf": [
        1, 3, 5, 10
    ],
    "regressor__regressor__subsample": [
        0.7, 0.8, 1.0
    ]
}

# 3. Chronological cross-validation
def temporal_splits(df):

    years = pd.to_datetime(df["date"]).dt.year

    splits = []

    for validation_year in [2019, 2020, 2021]:

        train_idx = np.flatnonzero(
            years < validation_year
        )

        val_idx = np.flatnonzero(
            years == validation_year
        )

        splits.append((train_idx, val_idx))

    return splits


# 4. RMSE with non-negative predictions
def clipped_rmse(y_true, y_pred):

    y_pred = np.maximum(y_pred, 0)

    return np.sqrt(
        mean_squared_error(y_true, y_pred)
    )


scorer = make_scorer(
    clipped_rmse,
    greater_is_better=False
)

results = []

# 5. Optimize each target
for target, scenario in TARGETS.items():

    print(f"\n=== TUNING {target.upper()} ===")

    train = pd.read_csv(
        f"data/splits_engineered/train_{scenario}.csv"
    )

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
        regressor=GradientBoostingRegressor(
            random_state=42
        ),
        func=np.log1p,
        inverse_func=np.expm1
    )

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("regressor", regressor)
    ])

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=N_ITER,
        scoring=scorer,
        cv=temporal_splits(train),
        random_state=42,
        n_jobs=-1,
        verbose=1,
        refit=True
    )

    search.fit(
        train[FEATURES],
        train[target]
    )

    model = search.best_estimator_

    predictions = np.maximum(
        model.predict(validation[FEATURES]),
        0
    )

    mae = mean_absolute_error(
        validation[target],
        predictions
    )

    rmse = clipped_rmse(
        validation[target],
        predictions
    )

    r2 = r2_score(
        validation[target],
        predictions
    )

    model_path = model_dir / f"{target}.joblib"

    joblib.dump(model, model_path)

    size_kb = model_path.stat().st_size / 1024

    results.append({
        "target": target,
        "scenario": scenario,
        "cv_rmse": -search.best_score_,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "model_size_kb": size_kb,
        "best_params": str(search.best_params_)
    })

    pd.DataFrame(search.cv_results_).to_csv(
        metrics_dir / f"tuning_{target}_details.csv",
        index=False
    )

    print("Best parameters:", search.best_params_)
    print("CV RMSE:", -search.best_score_)
    print("Validation MAE:", mae)
    print("Validation RMSE:", rmse)
    print("Validation R2:", r2)
    print("Model size (KiB):", size_kb)

# 6. Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    metrics_dir / "tuning_results.csv",
    index=False
)

print("\n=== FINAL TUNING RESULTS ===")

print(
    results_df.drop(
        columns=["best_params"]
    ).to_string(index=False)
)

print("\nHyperparameter tuning completed.")