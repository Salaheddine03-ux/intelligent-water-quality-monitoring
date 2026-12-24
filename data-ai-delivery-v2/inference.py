from pathlib import Path
import json

import pandas as pd
import numpy as np
import joblib

from feature_engineering import (
    BASE_FEATURES,
    create_features
)

# 1. Model directory

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "final_v2"

# 2. Load metadata

with open(
    MODEL_DIR / "model_info.json",
    encoding="utf-8"
) as f:

    MODEL_INFO = json.load(f)

FEATURES = MODEL_INFO["features"]

TARGETS = MODEL_INFO["targets"]

SUPPORTED_STATIONS = set(
    MODEL_INFO["stations"]
)

# 3. Load models once

MODELS = {
    target: joblib.load(
        MODEL_DIR /
        MODEL_INFO["models"][target]["file"]
    )
    for target in TARGETS
}


# 4. Prediction function

def predict(reading: dict) -> dict:

    if not isinstance(reading, dict):

        raise TypeError(
            "Reading must be a dictionary."
        )

    required = BASE_FEATURES + [
        "station",
        "date"
    ]

    missing = [
        key for key in required
        if key not in reading
    ]

    if missing:

        raise ValueError(
            f"Missing fields: {missing}"
        )

    station = str(reading["station"]).strip()

    if station not in SUPPORTED_STATIONS:

        raise ValueError(
            f"Unsupported station: {station}"
        )

    date = pd.to_datetime(
        reading["date"],
        errors="raise"
    )

    if pd.isna(date):

        raise ValueError("Invalid date.")

    clean_reading = {
        "station": station,
        "date": date
    }

    # Validate numerical values

    for feature in BASE_FEATURES:

        value = float(reading[feature])

        if not np.isfinite(value):

            raise ValueError(
                f"Invalid value: {feature}"
            )

        clean_reading[feature] = value

    if not 0 <= clean_reading["ph"] <= 14:

        raise ValueError("Invalid pH.")

    for feature in [
        "salinity",
        "turbidity",
        "do_mg_l"
    ]:

        if clean_reading[feature] < 0:

            raise ValueError(
                f"{feature} cannot be negative."
            )

    # 5. Feature engineering

    df = pd.DataFrame([clean_reading])

    df = create_features(df)

    # 6. Predict nutrients

    result = {
        "station": station,
        "date": date.isoformat(),
        "unit": "mg/L"
    }

    for target, model in MODELS.items():

        prediction = float(
            model.predict(df[FEATURES])[0]
        )

        if not np.isfinite(prediction):

            raise ValueError(
                f"Invalid prediction: {target}"
            )

        result[f"{target}_estimated"] = max(
            prediction, 0.0
        )

    return result


# 7. Example

if __name__ == "__main__":

    reading = {
        "station": "DM3",
        "date": "2025-01-15",
        "temperature": 23.5,
        "ph": 8.1,
        "salinity": 28.4,
        "turbidity": 5.2,
        "do_mg_l": 6.8
    }

    result = predict(reading)

    print(
        json.dumps(
            result,
            indent=4
        )
    )