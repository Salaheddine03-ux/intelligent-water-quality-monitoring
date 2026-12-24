from pathlib import Path
import pandas as pd

# Load training data only
df = pd.read_csv(
    "data/splits/train_recent.csv",
    parse_dates=["date"]
)

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.to_period("M")

# Analyze each station
stations = df.groupby(["station", "zone"]).agg(
    observations=("date", "size"),
    years_covered=("year", "nunique"),
    months_covered=("month", "nunique"),
    nitrate_censored_rate=("nitrate_censored", "mean"),
    tin_censored_rate=("tin_censored", "mean"),
    orthophosphate_censored_rate=(
        "orthophosphate_censored", "mean"
    )
).reset_index()

# Temporal coverage
stations["coverage_pct"] = (
    stations["months_covered"] / 84 * 100
)

# Average censoring rate
stations["avg_censored_pct"] = stations[
    [
        "nitrate_censored_rate",
        "tin_censored_rate",
        "orthophosphate_censored_rate"
    ]
].mean(axis=1) * 100

# Rank stations by coverage and data quality
stations = stations.sort_values(
    ["months_covered", "avg_censored_pct", "observations"],
    ascending=[False, True, False]
)

# Save results
output_dir = Path("outputs/metrics")
output_dir.mkdir(parents=True, exist_ok=True)

stations.to_csv(
    output_dir / "station_analysis.csv",
    index=False
)

print("\n=== TOP 30 STATIONS ===")

print(stations[
    [
        "station",
        "zone",
        "observations",
        "years_covered",
        "months_covered",
        "coverage_pct",
        "avg_censored_pct"
    ]
].head(30).round(2).to_string(index=False))

print("\n=== STATIONS PER ZONE ===")
print(stations.groupby("zone")["station"].nunique())

print("\n=== FULL TEMPORAL COVERAGE ===")
print("Stations covering all 84 months:")
print((stations["months_covered"] == 84).sum())

print("\nStation analysis completed successfully.")