# Spatiotemporal Demand Forecasting with Gradient Boosting Ensembles

This repository contains a reproducible tabular forecasting pipeline for predicting demand across geohash cells and 15-minute time slots.

## Overview

The pipeline combines temporal, spatial, road, weather, and demand-history signals. It is designed for a short-horizon forecasting setting where the latest observed day is used to estimate demand for the next inference period.

The main stages are:

1. Validate and load `train.csv` and `test.csv`.
2. Parse timestamps, 15-minute slots, and geohash locations.
3. Build time-aware, spatial, profile, road, and weather features.
4. Tune LightGBM, XGBoost, and CatBoost models with Optuna.
5. Average seven seeds per model family.
6. Combine predictions with validation-based blending and five-fold Ridge stacking.
7. Apply geohash calibration, road-type bounds, and pseudo-label lag refinement.
8. Write the final submission CSV.

## Repository contents

- `AttentionIsAllWeSee.py`: End-to-end training, blending, calibration, and submission pipeline.
- `requirements.txt`: Python dependencies.

Datasets, trained models, generated submissions, and large intermediate files are intentionally excluded from this repository.

## Data format

Place the following files in one directory:

```text
dataset/
├── train.csv
└── test.csv
```

The data should contain the demand target in the training file together with timestamp, geohash, road, weather, and related context columns expected by the script.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

## Run

Validate the setup:

```bash
python3 AttentionIsAllWeSee.py \
  --validate-setup \
  --data-dir /path/to/dataset \
  --output-dir ./outputs
```

Run the full pipeline:

```bash
python3 AttentionIsAllWeSee.py \
  --data-dir /path/to/dataset \
  --output-dir ./outputs
```

The final prediction file is written to:

```text
outputs/AttentionIsAllWeSee.csv
```

## Modeling details

The feature set includes time-slot lags, transition curves, nearby-cell demand, PCA-based daily profiles, road-type ratios, demand-per-lane features, and weather changes. Model selection uses time-aware validation and out-of-fold predictions to reduce leakage during feature construction and stacking.

The final system uses a two-round pseudo-label loop with 15-, 30-, 45-, and 60-minute lag features. The refined prediction is blended with the supervised prediction so the pseudo-label signal does not replace the direct model output.

## Reproducibility

The script fixes the main Python and NumPy seeds and trains seven seeds for each gradient-boosting family. GPU execution is used when available; use `--cpu` to force CPU execution.

## License and attribution

This repository is intended to document the project implementation. Check the licenses of the datasets and external libraries before redistribution or commercial use.
