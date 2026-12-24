# Intelligent Water Quality Monitoring — Data & AI

## 1. Project Overview

This module provides virtual nutrient sensing for a virtualized Edge-Cloud water quality monitoring infrastructure.

Machine learning models estimate nitrate and Total Inorganic Nitrogen (TIN) concentrations using five measurable water quality parameters.

## 2. Dataset

Source: Hong Kong Environmental Protection Department (EPD) — Marine Water Quality Historical Data.

- Historical period: 1995–2025
- Raw observations: 81,419
- Cleaned surface water observations: 28,616
- Original stations: 94
- Selected stations: 15
- Water control zones covered: 10
- Selected dataset: 5,484 observations

## 3. Input Features

| Feature | Unit |
|---|---|
| temperature | °C |
| ph | Dimensionless |
| salinity | psu |
| turbidity | NTU |
| do_mg_l | mg/L |

## 4. Machine Learning Models

The selected models use Gradient Boosting Regression with a logarithmic target transformation.

A chronological data split was applied to prevent training on future observations.

| Target | Training period | Test period |
|---|---|---|
| Nitrate | 1995–2023 | 2024–2025 |
| TIN | 2015–2023 | 2024–2025 |

## 5. Final Test Results

| Metric | Nitrate | TIN |
|---|---:|---:|
| R² | 0.6901 | 0.6250 |
| MAE (mg/L) | 0.078596 | 0.119456 |
| RMSE (mg/L) | 0.139234 | 0.176268 |
| RMSE reduction vs baseline | 44.78% | 38.77% |
| Model size (KiB) | 189.65 | 189.44 |

Orthophosphate was investigated but excluded from the final deployment because of insufficient predictive performance.

## 6. Local Resource Benchmark

| Metric | Nitrate | TIN |
|---|---:|---:|
| Mean latency | 1.36 ms | 1.82 ms |
| P95 latency | 3.56 ms | 4.18 ms |
| Predictions per second | 731 | 548 |

Benchmark environment: Windows 11, Python 3.14.5, 8 physical CPU cores, 12 logical CPU cores and 15.71 GiB RAM.

These measurements are local reference results, not Edge or Cloud VM measurements.

## 7. Installation

Use Python 3.14.5 and the provided dependency versions.

`pip install -r requirements-inference.txt`

## 8. Integration

Import the prediction function:

`from inference import predict`

The function accepts a dictionary containing station, date and the five input features.

Example input:

```json
{
    "station": "DM3",
    "date": "2025-01-15",
    "temperature": 23.5,
    "ph": 8.1,
    "salinity": 28.4,
    "turbidity": 5.2,
    "do_mg_l": 6.8
}
```

Example output:

```json
{
    "station": "DM3",
    "date": "2025-01-15",
    "unit": "mg/L",
    "nitrate_estimated": 0.234261,
    "tin_estimated": 0.494257
}
```

Models are loaded once when the inference module is imported.

## 9. Demonstration Dataset

The hk_demo.csv file contains 360 historical observations from 15 stations covering 2024–2025.

It contains only the input features and observation identifiers. Actual nutrient concentrations are excluded from the simulator input.

## 10. Limitations

- Models are validated on 15 selected stations.
- Historical measurements are replayed to simulate sensor readings.
- Predictions are estimates and do not replace laboratory measurements.
- Measurements below detection limits were approximated using half the detection limit.
- Edge and Cloud deployment performance must be evaluated separately.
- Runtime and dependency compatibility must be verified on the target virtual machines.