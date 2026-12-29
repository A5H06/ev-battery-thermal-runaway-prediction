# Phase 5: XGBoost model

Explanations and charts: `xgboost_model/training.ipynb`.

## How to run it

In a terminal, or the VS Code terminal, from the project folder:

```powershell
pip install -r requirements.txt
python xgboost_model/train.py
python xgboost_model/evaluate.py
python xgboost_model/plots.py
python xgboost_model/predict.py
python -m pytest tests
```

In Google Colab (not tested yet), upload the project folder to Google Drive first, then run:

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/EV_BATTERY_THERMAL_RUNAWAY_PREDICTION
!pip install -r requirements.txt
!python xgboost_model/train.py
!python xgboost_model/evaluate.py
```

## Files

| File | Purpose |
|---|---|
| `xgboost_model/preprocessing.py` | Loads the data, lists features and folds |
| `xgboost_model/train.py` | Tuning, training and saving. Uses folds 2 to 5 only |
| `xgboost_model/evaluate.py` | Test set and rotation results, with simple alarms for comparison |
| `xgboost_model/plots.py` | Six charts in `documentation/figures/` |
| `xgboost_model/predict.py` | `predict(temperatures)`, used by the backend |
| `xgboost_model/saved_model/xgboost_model.json` | Chance of ignition within 180 s |
| `xgboost_model/saved_model/xgboost_critical_model.json` | Chance of ignition within 60 s |
| `xgboost_model/saved_model/model_config.json` | Features, settings, alarm levels and training experiments |
| `evaluation/scoring.py` | Metrics shared by both models |
| `evaluation/metrics/` | Tuning table, results and every prediction |

## Method

| Step | Choice |
|---|---|
| Inputs | Temperature, heating rate over 10 s and 30 s, change in heating rate |
| Tuning | 24 random settings on 2 feature sets, scored on 4 rotating folds of whole experiments |
| Final settings | 98 trees, depth 3, learning rate 0.1 |
| Class imbalance | Lower alarm level (0.196), chosen with the F2 score. Class weights gave no clear gain and distorted the probabilities |
| Risk score | Probability of ignition within 180 s, times 100 |
| Warning status | Risk score at or above 19.6 for 5 seconds in a row |
| Critical status | The 60 s model at or above 0.082 for 5 seconds in a row |
| Scaling | None. Decision trees do not need it |

## Results

**Test set:** 15 experiments, not used for training, tuning or choosing features.

| | XGBoost | Temperature alarm | Temperature and rate alarm |
|---|---|---|---|
| Accuracy | **0.92** | 0.83 | 0.84 |
| Precision | **0.74** | 0.54 | 0.56 |
| Recall | 0.94 | **0.98** | 0.96 |
| F1 | **0.83** | 0.69 | 0.71 |
| ROC-AUC | **0.98** | 0.95 | n/a |
| PR-AUC | **0.90** | 0.79 | n/a |
| False alarm rate (readings) | **8%** | 21% | 19% |
| Ignitions with no alarm | 0 of 11 | 0 of 11 | 0 of 11 |
| Median warning time | 215 s | 212 s | 205 s |

**Rotation:** every fold takes a turn as the test set, 75 experiments in total. Folds 2 to 5 helped choose the settings, so this is slightly optimistic.

| | XGBoost | Temperature alarm | Temperature and rate alarm |
|---|---|---|---|
| Precision | **0.67** | 0.50 | 0.52 |
| Recall | 0.94 | **0.96** | 0.93 |
| ROC-AUC | **0.97** | 0.91 | n/a |
| PR-AUC | **0.86** | 0.65 | n/a |
| False alarm rate (readings) | **11%** | 23% | 20% |
| Ignitions with no alarm | 0 of 56 | 0 of 56 | 0 of 56 |
| Median warning time | 199 s | 210 s | 205 s |
| Shortest warning time | 138 s | 123 s | 122 s |
| Cells that did not ignite but had an alarm | 17 of 19 | 18 of 19 | 18 of 19 |
| Share of their scored cooling time in alarm | **33%** | 65% | 51% |

The last 180 s of each saved cell is not scored, so the last row covers only the first part of the cooling. Over the full recordings it is 18% for XGBoost and 54% for the temperature alarm (`evaluation/cooling_check.py`).

When whole experiments are redrawn at random, the 95% ranges for XGBoost are 0.92 to 0.96 for recall, 0.57 to 0.76 for precision and 8% to 15% for the false alarm rate.

**Critical level (60 s model, rotation):** recall 0.94, precision 0.48, median warning 89 s. It alerted at least 60 s ahead in 44 of 56 ignitions.

![Confusion matrix](figures/xgb_confusion_matrix.png)
![ROC and precision-recall curves](figures/xgb_roc_pr.png)
![SHAP summary](figures/xgb_shap_summary.png)
![Two test-set cells](figures/xgb_examples.png)

## Limitations

- **The gain is fewer false alarms, not more ignitions caught.** Simple alarms also caught every ignition.
- **Most saved cells still caused an alarm.** They were on course to ignite until the heater was switched off, which the model cannot foresee.
- **The alarm often comes early.** In 35 of 56 ignited tests it began more than 180 s before ignition.
- **A noisy sensor hurts.** With 0.5 °C of simulated noise on the validation folds, false alarms rose from 11% to 17% of readings.
- **One kind of failure.** All tests used single cells and the same kind of heater. Nothing here shows how the model would do in a car, in a battery pack, or after a crash or internal short circuit.
- **Few independent examples.** There are 75 experiments, and only 19 did not ignite.
- **Earlier use of the test experiments.** Phases 1 to 3 described all 75 experiments, including a simple 140 °C alarm. No XGBoost feature, setting or alarm level was chosen from the test set.

## Next

The LSTM is described in `phase6_lstm.md`. It uses the same rows, labels, folds and scoring code.
