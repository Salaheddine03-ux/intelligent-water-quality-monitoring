from pathlib import Path
import json
import math

import joblib
import pandas as pd

# 1. Model directory
BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "final"

# 2. Load metadata
with open(
    MODEL_DIR / "model_info.json",
    encoding="utf-8"
) as file:
    MODEL_INFO = json.load(file)

FEATURES = MODEL_INFO["features"]
TARGETS = MODEL_INFO["targets"]

SUPPORTED_STATIONS = set(MODEL_INFO["stations"])

# 3. Load models once at startup
MODELS = {
    target: joblib.load(
        MODEL_DIR / MODEL_INFO["models"][target]["file"]
    )
    for target in TARGETS
}


# 4. Prediction function
def predict(reading: dict) -> dict:

    if not isinstance(reading, dict):
        raise TypeError("Reading must be a dictionary.")

    # Validate required features
    missing = [
        feature
        for feature in FEATURES
        if feature not in reading
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    # Convert and validate numerical values
    values = {}

    for feature in FEATURES:

        value = float(reading[feature])

        if not math.isfinite(value):
            raise ValueError(
                f"Invalid value for {feature}"
            )

        values[feature] = value

    # Basic physical validation
    if not 0 <= values["ph"] <= 14:
        raise ValueError("pH must be between 0 and 14.")

    for feature in [
        "salinity",
        "turbidity",
        "do_mg_l"
    ]:

        if values[feature] < 0:
            raise ValueError(
                f"{feature} cannot be negative."
            )

    # Prepare input in the correct feature order
    X = pd.DataFrame(
        [values],
        columns=FEATURES
    )

    # Predict nutrient concentrations
    result = {
        "station": reading.get("station"),
        "date": reading.get("date"),
        "unit": "mg/L"
    }

    for target, model in MODELS.items():

        prediction = float(
            model.predict(X)[0]
        )

        if not math.isfinite(prediction):
            raise ValueError(
                f"Invalid prediction for {target}"
            )

        result[f"{target}_estimated"] = max(
            prediction, 0.0
        )

    # Warn about unsupported stations
    station = reading.get("station")

    if station not in SUPPORTED_STATIONS:

        result["warning"] = (
            "Station outside the validated model scope."
        )

    return result


# 5. Local demonstration
if __name__ == "__main__":

    sample = {
        "station": "DM3",
        "date": "2025-01-15",
        "temperature": 23.5,
        "ph": 8.1,
        "salinity": 28.4,
        "turbidity": 5.2,
        "do_mg_l": 6.8
    }

    result = predict(sample)

    print(json.dumps(
        result,
        indent=4
    ))