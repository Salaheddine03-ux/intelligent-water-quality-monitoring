from pathlib import Path
import time
import json
import platform

import pandas as pd
import numpy as np
import joblib
import psutil

from feature_engineering import (
    create_features,
    NUMERIC_FEATURES
)

FEATURES = NUMERIC_FEATURES + ["station"]

TARGETS = [
    "nitrate",
    "tin",
    "orthophosphate"
]

N_WARMUP = 50
N_PREDICTIONS = 1000

model_dir = Path("models/final_v2")
metrics_dir = Path("outputs/metrics")

metrics_dir.mkdir(parents=True, exist_ok=True)

validation = pd.read_csv(
    "data/splits_engineered/validation.csv"
)

X = validation[FEATURES]

samples = [
    X.iloc[[i % len(X)]]
    for i in range(N_PREDICTIONS)
]

process = psutil.Process()

results = []

models = {}

# Individual model benchmark

for target in TARGETS:

    print(f"\n=== BENCHMARK: {target.upper()} ===")

    model_path = model_dir / f"{target}.joblib"

    memory_before = process.memory_info().rss

    start = time.perf_counter()

    model = joblib.load(model_path)

    loading_time = (
        time.perf_counter() - start
    ) * 1000

    memory_after = process.memory_info().rss

    models[target] = model

    # Warm-up

    for i in range(N_WARMUP):

        model.predict(samples[i])

    latencies = []

    cpu_before = time.process_time()

    wall_before = time.perf_counter()

    # Single observation predictions

    for sample in samples:

        start = time.perf_counter_ns()

        prediction = np.maximum(
            model.predict(sample),
            0
        )

        elapsed = (
            time.perf_counter_ns() - start
        ) / 1_000_000

        latencies.append(elapsed)

    wall_elapsed = (
        time.perf_counter() - wall_before
    )

    cpu_elapsed = (
        time.process_time() - cpu_before
    )

    result = {
        "target": target,
        "model_size_kib":
            model_path.stat().st_size / 1024,
        "loading_time_ms": loading_time,
        "ram_delta_mib":
            (memory_after - memory_before) / 1024**2,
        "process_ram_mib":
            process.memory_info().rss / 1024**2,
        "mean_latency_ms": np.mean(latencies),
        "median_latency_ms": np.median(latencies),
        "p95_latency_ms": np.percentile(latencies, 95),
        "p99_latency_ms": np.percentile(latencies, 99),
        "cpu_pct_one_core":
            100 * cpu_elapsed / wall_elapsed,
        "predictions_per_second":
            N_PREDICTIONS / wall_elapsed
    }

    results.append(result)

    for key, value in result.items():

        print(f"{key}: {value}")

# Combined inference benchmark

print("\n=== COMBINED INFERENCE ===")

combined_latencies = []

raw_samples = [
    validation.iloc[[i % len(validation)]][[
        "station",
        "date",
        "temperature",
        "ph",
        "salinity",
        "turbidity",
        "do_mg_l"
    ]]
    for i in range(N_PREDICTIONS)
]

def predict_all(raw_sample):

    engineered = create_features(raw_sample)

    return {
        target: float(
            np.maximum(
                model.predict(engineered[FEATURES])[0],
                0
            )
        )
        for target, model in models.items()
    }

for sample in raw_samples[:N_WARMUP]:

    predict_all(sample)

cpu_before = time.process_time()
wall_before = time.perf_counter()

for sample in raw_samples:

    start = time.perf_counter_ns()

    predict_all(sample)

    elapsed = (
        time.perf_counter_ns() - start
    ) / 1_000_000

    combined_latencies.append(elapsed)

wall_elapsed = time.perf_counter() - wall_before

cpu_elapsed = time.process_time() - cpu_before

combined_results = {
    "models_count": len(models),
    "total_model_size_kib": sum(
        r["model_size_kib"] for r in results
    ),
    "mean_latency_ms": np.mean(combined_latencies),
    "median_latency_ms": np.median(combined_latencies),
    "p95_latency_ms": np.percentile(
        combined_latencies, 95
    ),
    "p99_latency_ms": np.percentile(
        combined_latencies, 99
    ),
    "process_ram_mib":
        process.memory_info().rss / 1024**2,
    "cpu_pct_one_core":
        100 * cpu_elapsed / wall_elapsed,
    "readings_per_second":
        N_PREDICTIONS / wall_elapsed
}

for key, value in combined_results.items():

    print(f"{key}: {value}")

# Save metrics

pd.DataFrame(results).to_csv(
    metrics_dir / "benchmark_results_v2.csv",
    index=False
)

pd.DataFrame([combined_results]).to_csv(
    metrics_dir / "combined_benchmark_v2.csv",
    index=False
)

environment = {
    "os": platform.platform(),
    "processor": platform.processor(),
    "python": platform.python_version(),
    "physical_cores": psutil.cpu_count(logical=False),
    "logical_cores": psutil.cpu_count(logical=True),
    "ram_gib": psutil.virtual_memory().total / 1024**3
}

with open(
    metrics_dir / "benchmark_environment_v2.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(environment, f, indent=4)

print("\nBenchmark V2 completed.")