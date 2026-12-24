from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from catboost import CatBoostRegressor

from sklearn.compose import TransformedTargetRegressor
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

N_ITER = 20

model_dir = Path("models/catboost_tuned")
metrics_dir = Path("outputs/metrics")

model_dir.mkdir(parents=True, exist_ok=True)
metrics_dir.mkdir(parents=True, exist_ok=True)

validation = pd.read_csv(
    "data/splits_engineered/validation.csv"
)

# 2. Hyperparameters

param_distributions = {
    "regressor__iterations": [100, 150, 200, 300],
    "regressor__depth": [3, 4, 5, 6],
    "regressor__learning_rate": [0.02, 0.03, 0.05, 0.1],
    "regressor__l2_leaf_reg": [1, 3, 5, 10],
    "regressor__random_strength": [0.5, 1, 2]
}

# 3. Temporal cross-validation

def temporal_splits(df):

    years = pd.to_datetime(df["date"]).dt.year

    splits = []

    for year in [2019, 2020, 2021]:

        train_idx = np.flatnonzero(years < year)

        val_idx = np.flatnonzero(years == year)

        splits.append((train_idx, val_idx))

    return splits


# 4. Evaluation metric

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

# 5. Model optimization

for target, scenario in TARGETS.items():

    print(f"\n=== CATBOOST TUNING: {target.upper()} ===")

    train = pd.read_csv(
        f"data/splits_engineered/train_{scenario}.csv"
    )

    model = TransformedTargetRegressor(
        regressor=CatBoostRegressor(
            cat_features=("station",),
            loss_function="RMSE",
            random_seed=42,
            thread_count=2,
            verbose=False,
            allow_writing_files=False
        ),
        func=np.log1p,
        inverse_func=np.expm1
    )

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=N_ITER,
        scoring=scorer,
        cv=temporal_splits(train),
        random_state=42,
        n_jobs=2,
        verbose=1,
        refit=True
    )

    search.fit(
        train[FEATURES],
        train[target]
    )

    best_model = search.best_estimator_

    predictions = np.maximum(
        best_model.predict(validation[FEATURES]),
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

    joblib.dump(best_model, model_path)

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
        metrics_dir / f"catboost_tuning_{target}.csv",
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
    metrics_dir / "catboost_tuning_results.csv",
    index=False
)

print("\n=== FINAL CATBOOST TUNING RESULTS ===")

print(
    results_df.drop(
        columns=["best_params"]
    ).to_string(index=False)
)

print("\nCatBoost tuning completed.")