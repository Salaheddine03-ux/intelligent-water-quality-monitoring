"""Thin wrapper around the Data team's model package (folder data-ai-delivery-v2/, not modified).

predict_all()     -> calls the Data team's predict() unchanged (all 3 nutrients).
predict_targets() -> same models, but only the requested nutrients (used in HYBRID mode).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# In Docker the Data team package is copied to /app/ai; outside Docker it is read
# directly from the Data team folder data-ai-delivery-v2/ of this repository.
AI_DIR = ROOT / "ai"
if not AI_DIR.is_dir():
    AI_DIR = ROOT / "data-ai-delivery-v2"
sys.path.insert(0, str(AI_DIR))

import pandas as pd  # noqa: E402

import inference  # noqa: E402  (Data team module, loads the models once)
from feature_engineering import create_features  # noqa: E402

ALL_TARGETS = list(inference.TARGETS)


def to_reading(message: dict) -> dict:
    """Convert an MQTT message into the input format expected by predict()."""
    return {"station": message["station"], "date": message["date"], **message["measurements"]}


def predict_all(message: dict) -> dict:
    result = inference.predict(to_reading(message))
    return {t: result[f"{t}_estimated"] for t in ALL_TARGETS}


def predict_targets(message: dict, targets: list[str]) -> dict:
    # Validation is done by the full predict() path in the other modes; here we only
    # reuse the same feature engineering and models for a subset of nutrients.
    reading = to_reading(message)
    if reading["station"] not in inference.SUPPORTED_STATIONS:
        raise ValueError(f"Unsupported station: {reading['station']}")
    df = create_features(pd.DataFrame([reading]))
    out = {}
    for t in targets:
        out[t] = max(float(inference.MODELS[t].predict(df[inference.FEATURES])[0]), 0.0)
    return out
