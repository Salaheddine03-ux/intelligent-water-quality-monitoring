from pathlib import Path
from time import perf_counter

import gc
import os
import platform
import json

import pandas as pd
import numpy as np
import joblib
import psutil

# 1. Configuration
features = [
    "temperature",
    "ph",
    "salinity",
    "turbidity",
    "do_mg_l"
]

targets = ["nitrate", "tin"]

N_RUNS = 1000

process = psutil.Process(os.getpid())

# 2. Load benchmark inputs
df = pd.read_csv(
    "data/splits_15/validation.csv"
)

samples = [
    df[features].iloc[[i]]
    for i in range(len(df))
]

results = []

# 3. Benchmark each model
for target in targets:

    print(f"\n=== BENCHMARK: {target.upper()} ===")

    model_path = Path(
        f"models/final/{target}.joblib"
    )

    gc.collect()

    # RAM before loading
    ram_before = process.memory_info().rss

    # Model loading time
    start = perf_counter()

    model = joblib.load(model_path)

    loading_time_ms = (
        perf_counter() - start
    ) * 1000

    # RAM after loading
    ram_after = process.memory_info().rss

    ram_delta_mb = (
        ram_after - ram_before
    ) / (1024 ** 2)

    # Warm-up
    for i in range(50):
        model.predict(samples[i % len(samples)])

    # CPU time before benchmark
    cpu_before = process.cpu_times()

    latencies = []

    benchmark_start = perf_counter()

    # Single-record inference
    for i in range(N_RUNS):

        sample = samples[i % len(samples)]

        start = perf_counter()

        prediction = np.maximum(
            model.predict(sample), 0
        )

        elapsed_ms = (
            perf_counter() - start
        ) * 1000

        latencies.append(elapsed_ms)

    total_time = perf_counter() - benchmark_start

    # CPU time after benchmark
    cpu_after = process.cpu_times()

    cpu_seconds = (
        cpu_after.user - cpu_before.user
        + cpu_after.system - cpu_before.system
    )

    cpu_usage = (
        cpu_seconds / total_time
    ) * 100

    throughput = N_RUNS / total_time

    size_kb = model_path.stat().st_size / 1024

    result = {
        "target": target,
        "model_size_kb": size_kb,
        "loading_time_ms": loading_time_ms,
        "ram_delta_mb": ram_delta_mb,
        "process_ram_mb":
            process.memory_info().rss / (1024 ** 2),
        "mean_latency_ms": np.mean(latencies),
        "median_latency_ms": np.median(latencies),
        "p95_latency_ms": np.percentile(latencies, 95),
        "p99_latency_ms": np.percentile(latencies, 99),
        "cpu_usage_pct": cpu_usage,
        "predictions_per_second": throughput,
        "iterations": N_RUNS
    }

    results.append(result)

    for key, value in result.items():

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    del model
    gc.collect()

# 4. Save benchmark results
output_dir = Path("outputs/metrics")

output_dir.mkdir(parents=True, exist_ok=True)

pd.DataFrame(results).to_csv(
    output_dir / "benchmark_results.csv",
    index=False
)

# 5. Save execution environment
environment = {
    "os": platform.platform(),
    "processor": platform.processor(),
    "python_version": platform.python_version(),
    "physical_cpu_cores": psutil.cpu_count(logical=False),
    "logical_cpu_cores": psutil.cpu_count(logical=True),
    "total_ram_gb": round(
        psutil.virtual_memory().total / (1024 ** 3),
        2
    )
}

with open(
    output_dir / "benchmark_environment.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(environment, file, indent=4)

print("\n=== EXECUTION ENVIRONMENT ===")

print(json.dumps(environment, indent=4))

print("\nBenchmark completed successfully.")