# Guide to the LSTM model

This is the second model for our project: an LSTM that warns when a battery cell is about to ignite. It is tuned, trained and tested. Your job is to understand it well enough to run it, explain it and answer questions about it.

**Start with** `training.ipynb` in this folder, with this guide next to it. The full results are in `documentation/phase6_lstm.md`.

## 1. The task

From surface temperature alone, one reading per second, the model answers two questions:

- What is the chance of ignition within **180 seconds**? This gives the risk score and the Warning status.
- What is the chance of ignition within **60 seconds**? This gives the Critical status.

The data comes from NIST, which heated 75 single battery cells in a lab. 56 ignited and 19 did not. Read `documentation/phase2_nist_dataset.md` for the details.

## 2. How an LSTM differs from XGBoost

| | XGBoost | LSTM |
|---|---|---|
| Sees | 4 numbers we calculated, such as heating rate | The last 60 temperatures, in order |
| Finds the pattern by | Asking many small yes/no questions | Reading the sequence and keeping a memory |
| Explained with | SHAP | Charts of its predictions over time |

An LSTM reads one second at a time. At each step it decides what to forget, what to store and what to pass on. After the last reading, its memory is turned into the two probabilities.

**Sliding windows.** Each prediction uses the readings up to that moment and never later ones. With a window of 3:

| Second | Reading | Window the LSTM sees |
|---|---|---|
| 0 | 20 | 20, 20, 20 |
| 1 | 21 | 20, 20, 21 |
| 2 | 22 | 20, 21, 22 |
| 3 | 23 | 21, 22, 23 |

The start is padded by repeating the first reading.

## 3. Run it

You do not need a GPU.

**On your computer** (VS Code terminal, inside the project folder):

```powershell
pip install -r lstm_model/requirements.txt
python lstm_model/predict.py
python -m pytest tests/test_lstm_model.py
```

To train it again, which takes two to five minutes:

```powershell
python lstm_model/train.py
```

**In Google Colab** (these steps have not been tested yet): upload the whole project folder to Google Drive, then run this in a new notebook:

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/EV_BATTERY_THERMAL_RUNAWAY_PREDICTION
!pip install -r lstm_model/requirements.txt
!python lstm_model/predict.py
```

## 4. Read the code in this order

| File | What to look for |
|---|---|
| `preprocessing.py` | `make_windows`: how the sequences are built. `fit_scaler`: why it sees training data only |
| `model.py` | `forward`: the path from a window to two answers, in PyTorch |
| `network.py` | `run_network`: the same path as plain maths. The four gates (store, keep, new, show) are easy to see here. `predict_windows`: how five networks are averaged |
| `train.py` | `fit`: the training loop and early stopping. `held_out_predictions`: how each fold is predicted by networks that never saw it |
| `tune.py` | How 24 settings were compared, and why the best five were run three times |
| `evaluate.py` | The final test |
| `predict.py` | `predict(temperatures)`, which our backend uses |

## 5. How we got to the final model

1. **Tuning.** 24 random settings were compared on folds 2 to 5. A small network with a 60 s window won.
2. **Early stopping.** Each fold showed when training should stop. The typical answer was 18 epochs.
3. **Averaging.** Single networks scored from 0.198 to 0.211 depending on luck (lower is better). The average of five scored 0.192, so the final model uses five.
4. **Alarm level.** Chosen on the validation folds so that few ignitions are missed.
5. **Final test.** Fold 1 was opened once, after everything above was fixed.

## 6. Rules that keep the comparison with XGBoost fair

1. **Whole experiments stay in one fold.** Readings from one cell are almost copies of each other.
2. **Temperature is the only input.** Time since heating began would work like a clock, because every cell had the same kind of heater. Charge level and capacity are left out because XGBoost does not use them.
3. **The window is at most 120 s.** A longer one would let the model see when heating began.
4. **Both models use `evaluation/scoring.py`** and nothing from each other's folders.
5. **The final test is done, so do not tune the model further.** If you change it anyway, judge it on the validation folds and say in the report that the test set had already been seen.

## 7. Check that you understand it

Try these before the presentation:

- [ ] Explain the sliding window table in section 2 without looking at the text.
- [ ] In the notebook, change `[:500]` to `[:300]` in the last code cell. Explain why the risk is lower.
- [ ] Draw the chart in section 9 of the notebook for another test-set cell: `plots.example_tests(ignited=7)`. The test-set cells that ignited are 7, 10, 14, 33, 44, 46, 53, 56, 59, 64 and 69. **This also replaces the saved chart**, so run `python lstm_model/plots.py` afterwards.
- [ ] Point to the place in `train.py` where training stops early.
- [ ] Explain why the model raised an alarm for Exp 45 even though it never ignited.

## 8. If something goes wrong

| Problem | What to do |
|---|---|
| `No module named 'torch'` | Only training needs it. Run `pip install torch` |
| `No such file ... nist_features.csv` | Run commands from the project folder, and check that `datasets/` was copied |
| `An Application Control policy has blocked this file` | Windows is blocking a library file, usually PyTorch. Predictions and the app still work, because they do not use PyTorch. To train, leave that protection on and use Colab or another computer |
| "This opens the test set" | That is a reminder in `evaluate.py`. The final test is already done, so you only need `--final` to reproduce it |
| Your scores differ slightly from someone else's | Normal. Different computers and PyTorch versions give small differences |

## 9. Questions you may be asked

**Why an LSTM?** The danger shows in how temperature changes over time. An LSTM reads the readings in order, so it can learn that pattern without us calculating it.

**Why is the alarm level not 0.5?** Missing an ignition is worse than a false alarm. The level is chosen with the F2 score, which counts recall more than precision.

**Why early stopping?** A network that trains too long starts to memorise the training cells. We find the epoch that did best on cells it had not seen, and train the final networks for that long.

**There are over 40,000 training windows. Is that a lot of data?** No. They come from only 60 experiments, and neighbouring windows are nearly identical.

**Why average five networks?** One network's score changes with its random start. The average of five was better than every single one of them.

**Why is the network so small?** Bigger ones did not score better. With only 60 training experiments, a large network mostly finds more to memorise.

**Do you use PyTorch or NumPy?** Both. PyTorch trains the networks, because it works out how to change every number. A trained network is only a set of numbers, so predicting takes a few lines of NumPy. We checked that both give the same answers.

**What are the limits?** All tests used single cells warmed by a heater in a lab. The results do not show how the model would do in a car, in a battery pack or after a crash.
