# Phase 3: Data checks, shared split and analysis

Full charts and code: `notebooks/dataset_analysis.ipynb`. Pattern-finding used the 60 training tests only.

## Data quality

| Check | Result |
|---|---|
| Duplicate readings | None |
| Missing seconds inside a test | None |
| Tests without data | Exp 3 and Exp 17, left out |
| Values filled in or outliers removed | None |
| Voltage and current distributions | Not possible; NIST did not measure them |

## Shared split

`datasets/processed/nist_split.csv` is the single split for XGBoost and the LSTM. **Do not create another one.** Whole experiments are assigned, so readings from one test never appear in two folds.

| Fold | Role | Tests | Ignited | Not ignited | 18650 | 21700 |
|---|---|---|---|---|---|---|
| 1 | Test | 15 | 11 | 4 | 9 | 6 |
| 2 | Train | 15 | 11 | 4 | 9 | 6 |
| 3 | Train | 15 | 11 | 4 | 8 | 7 |
| 4 | Train | 15 | 11 | 4 | 7 | 8 |
| 5 | Train | 15 | 12 | 3 | 8 | 7 |

- **Tuning:** train on three of folds 2 to 5, validate on the fourth, and rotate.
- **Final result:** train on folds 2 to 5 and test once on fold 1.
- **Extra check:** fold 1 holds only 4 tests without ignition, so one mistake changes the false-alarm rate by 25 points. After all settings are frozen, repeat the evaluation with each fold as the test set and report the average and spread.

## How well each feature works alone (ROC-AUC, 0.5 = guess, 1.0 = perfect)

| Feature | All readings | 140 °C or above |
|---|---|---|
| Heating rate, 30 s | 0.52 | **0.82** |
| Heating rate, 10 s | 0.51 | 0.80 |
| Charge level | 0.57 | 0.69 |
| Change in rate, 30 s | 0.73 | 0.67 |
| Temperature | **0.91** | 0.61 |

## Findings

1. Temperature is a good first alarm but separates hot cells poorly. Heating rate does the reverse, so the models need both.
2. Most of the signal comes late. The warning level (60 to 180 s) will be harder to predict than the critical level.
3. A falling temperature does not mean safe: several 21700 cells cooled and still ignited.
4. Temperature, temperature rise and 30 s mean carry the same information, as do the two heating rates. One from each group is enough.

## A limit that no model can remove

While the heater is on, a cell that will ignite and one that will be saved look the same. What separates them is when the researchers switched the heater off. False alarms during heating will therefore be reported separately from false alarms after cooling begins.
