# Phase 6: LSTM model

Explanations and charts: `lstm_model/training.ipynb`. Study guide: `lstm_model/README.md`.

## How to run it

In a terminal, or the VS Code terminal, from the project folder:

```powershell
pip install -r lstm_model/requirements.txt
python lstm_model/train.py
python lstm_model/evaluate.py --final
python lstm_model/plots.py
python lstm_model/predict.py
python -m pytest tests
```

`python lstm_model/tune.py` repeats the search for settings and takes 30 to 40 minutes. You only need it if you change the search.

## Files

| File | Purpose |
|---|---|
| `lstm_model/preprocessing.py` | Loads readings, makes sliding windows, scales them |
| `lstm_model/model.py` | The network in PyTorch, for training |
| `lstm_model/network.py` | The same network in NumPy, for predicting. It also averages the five networks |
| `lstm_model/tune.py` | Search for settings. Uses folds 2 to 5 only |
| `lstm_model/train.py` | Early stopping, alarm levels, final training. Uses folds 2 to 5 only |
| `lstm_model/evaluate.py` | Test set and rotation results |
| `lstm_model/plots.py` | Four charts in `documentation/figures/` |
| `lstm_model/predict.py` | `predict(temperatures)`, with the same input and output as the XGBoost version |
| `lstm_model/saved_model/lstm_model.pt` | The five trained networks, as PyTorch saves them |
| `lstm_model/saved_model/lstm_weights.npz` | The same numbers for NumPy. `predict.py` uses this file |
| `lstm_model/saved_model/model_config.json` | Settings, scaler, alarm levels and training experiments |
| `evaluation/metrics/lstm_*` | Tuning table, training history, results and every prediction |

## Method

| Step | Choice |
|---|---|
| Input | The last 60 temperatures, one per second |
| Channels | Temperature, and temperature compared with the latest reading |
| Scaling | Average 0 and spread 1, learned from training data only |
| Network | One LSTM layer with a memory of 16, dropout 0.2, then one output layer. 1,314 numbers to learn |
| Outputs | Chance of ignition within 180 s and within 60 s |
| Tuning | 24 random settings on 4 rotating folds of whole experiments. The best 5 were repeated with two more random seeds |
| Early stopping | Stops after 6 epochs without improvement. The typical best was 18 epochs |
| Final model | Average of 5 networks that differ only in their random start |
| Class imbalance | Lower alarm level (0.216), chosen with the F2 score, as for XGBoost |
| Warning status | Risk score at or above the alarm level for 5 seconds in a row |

**Why five networks?** One network's validation log loss ranged from 0.198 to 0.211, depending only on its random start. The average of all five scored 0.192. A learning rate that falls during training was also tried and did not help. Both decisions were made on the validation folds, before the test set was opened.

## Predicting without PyTorch

PyTorch trains the networks. To use them, the app needs only their 1,314 numbers each and a few lines of maths, which `network.py` does in NumPy. We added this because Windows blocked PyTorch on our computer for most of 29 December 2026.

**The model did not change.** On all 9,941 test readings, the answers equal the saved ones from PyTorch to 5 decimals, and every alarm is the same. The results below stay valid.

## Results

**Test set:** 15 experiments, not used for training, tuning or choosing the alarm level. It was opened once.

| | LSTM | Temperature alarm |
|---|---|---|
| Accuracy | **0.90** | 0.83 |
| Precision | **0.67** | 0.54 |
| Recall | 0.97 | **0.98** |
| F1 | **0.79** | 0.69 |
| ROC-AUC | **0.98** | 0.95 |
| PR-AUC | **0.90** | 0.79 |
| False alarm rate (readings) | **12%** | 21% |
| Ignitions with no alarm | 0 of 11 | 0 of 11 |
| Median warning time | 212 s | 212 s |

**Rotation:** every fold takes a turn as the test set, 75 experiments in total. Folds 2 to 5 helped choose the settings, so this is slightly optimistic.

| | LSTM | Temperature alarm |
|---|---|---|
| Precision | **0.65** | 0.50 |
| Recall | 0.93 | **0.96** |
| ROC-AUC | **0.97** | 0.91 |
| PR-AUC | **0.86** | 0.65 |
| False alarm rate (readings) | **12%** | 23% |
| Ignitions with no alarm | 0 of 56 | 0 of 56 |
| Median warning time | 192 s | **210 s** |
| Shortest warning time | 124 s | 123 s |
| Cells that did not ignite but had an alarm | 16 of 19 | 18 of 19 |
| Share of their scored cooling time in alarm | **37%** | 65% |

The last 180 s of each saved cell is not scored, so the last row covers only the first part of the cooling. Over the full recordings it is 26% for the LSTM and 54% for the temperature alarm (`evaluation/cooling_check.py`).

**Critical level (60 s output, rotation):** recall 0.95, precision 0.40. It alerted at least 60 s ahead in 51 of 56 ignitions.

![Training curves](figures/lstm_training_curves.png)
![Confusion matrix](figures/lstm_confusion_matrix.png)
![ROC and precision-recall curves](figures/lstm_roc_pr.png)
![Two test-set cells](figures/lstm_examples.png)

## Limitations

- **The gain over a simple alarm is fewer false alarms, not more ignitions caught.**
- **Most saved cells still caused an alarm** (16 of 19). They were on course to ignite until the heater was switched off.
- **The alarm often comes early.** In 34 of 56 ignited tests it began more than 180 s before ignition.
- **Harder to explain than XGBoost.** There is no SHAP breakdown for this model.
- **One kind of failure.** All tests used single cells and the same kind of heater. Nothing here shows how the model would do in a car, in a battery pack, or after a crash or internal short circuit.
- **Few independent examples.** There are 75 experiments, and only 19 did not ignite.
- **The test set has been used.** If the model is changed now, a new test score is no longer a first look, and the report must say so.
