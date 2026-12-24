# Intelligent Water Quality Monitoring — Data & AI

## 1. Project Overview

This module provides a machine learning-based virtual sensing solution for an Edge-Cloud water quality monitoring architecture.

The objective is to estimate nutrient concentrations from five commonly measured water quality parameters, reducing reliance on direct nutrient measurements.

## 2. Dataset

- Source: Hong Kong Environmental Protection Department (EPD).
- Historical period: 1995–2025.
- Raw observations: 81,419.
- Original monitoring stations: 94.
- Cleaned surface water observations: 28,616.
- Selected monitoring stations: 15 across 10 water control zones.
- Selected dataset: 5,484 observations.

Source: https://data.gov.hk/en-data/dataset/hk-epd-marineteam-marine-water-quality-historical-data-en

## 3. Input Parameters

| Parameter | Unit |
|---|---|
| Temperature | °C |
| pH | Dimensionless |
| Salinity | psu |
| Turbidity | NTU |
| Dissolved oxygen | mg/L |

Station identifier and observation date are also required.

## 4. Machine Learning Methodology

The pipeline includes:

- Data collection and cleaning.
- Treatment of censored measurements.
- Exploratory data analysis.
- Monitoring station selection.
- Chronological data splitting.
- Feature engineering.
- Model comparison.
- Temporal cross-validation.
- Hyperparameter optimization.
- Final model training and evaluation.

The final solution uses three CatBoost regression models with logarithmic target transformation and 11 input features.

## 5. Predictive Performance

Evaluation period: 2024–2025, covering 360 observations.

| Target | MAE (mg/L) | RMSE (mg/L) | R² |
|---|---:|---:|---:|
| Nitrate | 0.05858 | 0.10154 | 0.83518 |
| TIN | 0.08457 | 0.12678 | 0.80601 |
| Orthophosphate | 0.00769 | 0.01076 | 0.58185 |

Compared with the mean prediction baseline, RMSE was reduced by 59.73%, 55.96%, and 35.38%, respectively.

## 6. Computational Performance

Local benchmark results:

| Metric | Value |
|---|---:|
| Total model size | 345.94 KiB |
| Mean combined inference latency | 12.36 ms |
| P95 combined latency | 21.00 ms |
| P99 combined latency | 30.74 ms |
| Process memory usage | 205.36 MiB |
| Throughput | 80.87 readings/s |

The combined benchmark includes feature engineering and prediction of all three nutrients. Network communication and virtualization overhead are excluded.

## 7. Installation

The reference development environment uses Python 3.14.5.

Install the inference dependencies:

`python -m pip install -r requirements-inference.txt`

Run the standalone example:

`python inference.py`

## 8. Integration

Import the prediction function:

`from inference import predict`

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
    "date": "2025-01-15T00:00:00",
    "unit": "mg/L",
    "nitrate_estimated": 0.32312,
    "tin_estimated": 0.49183,
    "orthophosphate_estimated": 0.05587
}
```

Models are loaded once when the inference module is imported.

The prediction function is independent of MQTT, HTTP, database, and virtualization technologies.

## 9. Functional Validation

- Successful predictions: 360/360.
- Failed predictions: 0.
- Invalid input tests passed: 6/6.
- Physical consistency rate: 99.44%.
- Physical consistency violations: 2/360.

## 10. Limitations

- Models are specialized for 15 selected monitoring stations and surface water measurements.
- Orthophosphate predictions have moderate predictive performance and should be considered experimental.
- Censored measurements are approximated using half the detection limit.
- Independently trained models do not guarantee physical consistency in every prediction.
- The final evaluation reuses the test period previously evaluated in V1.
- Historical observations are replayed to simulate sensor readings.
- Computational benchmarks were performed locally on Windows, not on the target virtual machines.
- Deployment compatibility and Edge-Cloud performance must be validated in the target infrastructure.

## 11. Future Improvements

- Physically constrained nutrient prediction.
- Model generalization to additional monitoring stations.
- Temporal drift monitoring.
- Resource optimization for Edge deployment.
- Validation on new, unseen monitoring periods.