from pathlib import Path
import json

import pandas as pd
import numpy as np
import joblib
import sklearn

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Features
features = [
    "temperature",
    "ph",
    "salinity",
    "turbidity",
    "do_mg_l"
]

# 2. Load datasets
train_full = pd.read_csv(
    "data/splits_15/train_full.csv"
)

train_recent = pd.read_csv(
    "data/splits_15/train_recent.csv"
)

validation = pd.read_csv(
    "data/splits_15/validation.csv"
)

test = pd.read_csv(
    "data/splits_15/test.csv"
)

# 3. Final training datasets
datasets = {
    "nitrate": pd.concat(
        [train_full, validation],
        ignore_index=True
    ),

    "tin": pd.concat(
        [train_recent, validation],
        ignore_index=True
    )
}

X_test = test[features]

# 4. Output directories
model_dir = Path("models/final")
metrics_dir = Path("outputs/metrics")

model_dir.mkdir(parents=True, exist_ok=True)
metrics_dir.mkdir(parents=True, exist_ok=True)

results = []

metadata = {
    "features": features,
    "targets": ["nitrate", "tin"],
    "unit": "mg/L",
    "sklearn_version": sklearn.__version__,
    "numpy_version": np.__version__,
    "joblib_version": joblib.__version__,
    "stations": sorted(
        test["station"].unique().tolist()
    ),
    "models": {}
}

predictions_df = test[
    ["station", "date"] + features
].copy()

# 5. Train final models
for target, train in datasets.items():

    X_train = train[features]
    y_train = train[target]
    y_test = test[target]

    model = TransformedTargetRegressor(
        regressor=GradientBoostingRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            random_state=42
        ),
        func=np.log1p,
        inverse_func=np.expm1
    )

    model.fit(X_train, y_train)

    predictions = np.maximum(
        model.predict(X_test), 0
    )

    # Baseline
    baseline = DummyRegressor(strategy="mean")

    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    baseline_rmse = np.sqrt(
        mean_squared_error(
            y_test, baseline_predictions
        )
    )

    # Final evaluation
    mae = mean_absolute_error(
        y_test, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    improvement = (
        1 - rmse / baseline_rmse
    ) * 100

    # Save final model
    model_path = model_dir / f"{target}.joblib"

    joblib.dump(model, model_path)

    size_kb = model_path.stat().st_size / 1024

    results.append({
        "target": target,
        "train_observations": len(train),
        "test_observations": len(test),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "baseline_rmse": baseline_rmse,
        "rmse_improvement_pct": improvement,
        "model_size_kb": size_kb
    })

    metadata["models"][target] = {
        "algorithm": "GradientBoostingRegressor",
        "transformation": "log1p",
        "file": f"{target}.joblib",
        "training_start": train["date"].min(),
        "training_end": train["date"].max(),
        "training_observations": len(train),
        "test_r2": float(r2),
        "test_rmse": float(rmse)
    }

    predictions_df[f"{target}_actual"] = y_test

    predictions_df[f"{target}_predicted"] = predictions

    print(f"\n=== FINAL MODEL: {target.upper()} ===")
    print(f"Training observations: {len(train)}")
    print(f"Test observations: {len(test)}")
    print(f"MAE: {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2: {r2:.4f}")
    print(f"Baseline RMSE: {baseline_rmse:.6f}")
    print(f"RMSE improvement: {improvement:.2f}%")
    print(f"Model size: {size_kb:.2f} KB")

# 6. Save evaluation results
pd.DataFrame(results).to_csv(
    metrics_dir / "final_test_results.csv",
    index=False
)

predictions_df.to_csv(
    metrics_dir / "test_predictions.csv",
    index=False
)

# 7. Save metadata
with open(
    model_dir / "model_info.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metadata, file, indent=4)

print("\nFinal training completed successfully.")