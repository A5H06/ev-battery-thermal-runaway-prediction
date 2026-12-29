# Phase 4: Feature engineering

Explanations, charts and code: `notebooks/feature_engineering.ipynb`. Features were chosen on the 60 training tests only.

## Files

| File | Purpose |
|---|---|
| `data_preparation/features.py` | Every formula, in one place. Training and the backend both use it |
| `data_preparation/build_features.py` | Creates the feature dataset |
| `datasets/processed/nist_features.csv` | 52,296 readings, 16 features, labels and the shared fold |

## Features chosen

| Feature | Meaning | Role |
|---|---|---|
| `surface_temp_c` | Current temperature | Core |
| `dT_dt_10s` | Average heating rate over 10 s | Core |
| `dT_dt_30s` | Average heating rate over 30 s | Core |
| `dT_dt_change_30s` | Heating rate now minus 30 s ago | Core |
| `soc_percent`, `capacity_ah` | Charge level and rated capacity | Optional, compared in Phase 5 |

The core features need 41 readings (about 40 s) before the first prediction.

## Comparison (validation folds, readings at 140 °C or above)

| Feature set | Average ROC-AUC |
|---|---|
| Temperature only | 0.65 |
| Temperature + 30 s heating rate | 0.86 |
| **Core (4 features)** | **0.88** |
| Core + 60 s heating rate | 0.88 |
| Core + moving average and spread | 0.88 |
| Core + peak and climbing features | 0.87 |
| All 14 temperature features | 0.86 |
| Core + charge level and capacity | 0.90 |

Differences of 0.01 to 0.02 are smaller than the spread between folds, so only the gain from heating rate is clear. The scores were used to choose features, so they are slightly optimistic.

## Requested features and what happened to them

| Requested | Outcome |
|---|---|
| Temperature rise rate, temperature gradient over time | Kept |
| Moving average and standard deviation of temperature | Tested, no clear gain |
| Abnormal temperature patterns | Tested as drop from peak, climbing time and roughness; no clear gain |
| Time-based features | Time since peak and time above 130 °C tested, no clear gain. Time since heating began is banned because it acts as a clock |
| Voltage, current and resistance features | Not possible, not measured by NIST |
| Battery cycle features | Not possible, not recorded by NIST |

## For the LSTM

The LSTM should learn from sequences of `surface_temp_c`, not from this table. It must use the same labels, the same `fold` column and the same readings, so the two models are scored on identical rows.
