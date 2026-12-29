# Phase 7: XGBoost compared with the LSTM

## Short answer

**The two models are equally accurate on this data.** Every difference in accuracy, precision, recall, F1, ROC-AUC, PR-AUC and false alarm rate is small enough to be luck. Both are clearly better than a simple temperature alarm, because they give about half as many false alarms.

They do differ in how they behave:

| | Better model | Evidence |
|---|---|---|
| Explains its predictions | XGBoost | SHAP shows the reason for each one |
| Easy to install and retrain | XGBoost | 59 MB library against 610 MB, trains in 0.2 s against 20 s |
| Steady alarm | LSTM | 1.4 separate alarms per experiment against 2.6 |
| Copes with a noisy sensor | LSTM | False alarms rise by 1 point against 5, with 0.5 °C of simulated noise |

**Our choice:** XGBoost as the main model, because it is just as accurate and can explain itself. The LSTM runs beside it as a second opinion.

## How the comparison was made fair

- Both models were scored on exactly the same 52,296 readings from 75 experiments, with the same labels, folds and scoring code.
- Both had 24 random settings tried on the same training folds. XGBoost's 24 were tried on two sets of features.
- Alarm levels were chosen the same way for both.
- The test set (fold 1, 15 experiments) was not used to train or tune either model.
- Each difference has a 95% range, found by redrawing whole experiments at random. If the range includes zero, the difference could be luck.

## Results

**All 75 experiments.** Every fold takes a turn as the test set. This is the main result, because 15 experiments alone are too few to separate two similar models. Folds 2 to 5 helped choose the settings, so the scores are slightly optimistic for both.

| | XGBoost | LSTM | Temperature alarm | LSTM minus XGBoost (95% range) | Could be luck? |
|---|---|---|---|---|---|
| Accuracy | 0.90 | 0.89 | 0.81 | -1.6 to +0.2 points | Yes |
| Precision | 0.67 | 0.65 | 0.50 | -3.6 to +0.7 points | Yes |
| Recall | 0.94 | 0.93 | 0.96 | -1.7 to +0.5 points | Yes |
| F1 | 0.78 | 0.77 | 0.66 | -2.9 to +0.2 points | Yes |
| ROC-AUC | 0.97 | 0.97 | 0.91 | -0.6 to +0.3 points | Yes |
| PR-AUC | 0.86 | 0.86 | 0.65 | -2.2 to +2.2 points | Yes |
| False alarm rate (readings) | 11% | 12% | 23% | -0.5 to +1.8 points | Yes |
| Missed ignitions | 0 of 56 | 0 of 56 | 0 of 56 | | |
| Median warning time | 199 s | 192 s | 210 s | -22 to +7 s | Yes |
| Separate alarms per experiment | 2.6 | 1.4 | 1.0 | -1.6 to -0.7 | **No** |

**Test set only** (15 experiments):

| | XGBoost | LSTM | Temperature alarm |
|---|---|---|---|
| Accuracy | 0.92 | 0.90 | 0.83 |
| Precision | 0.74 | 0.67 | 0.54 |
| Recall | 0.94 | 0.97 | 0.98 |
| F1 | 0.83 | 0.79 | 0.69 |
| ROC-AUC | 0.98 | 0.98 | 0.95 |
| PR-AUC | 0.90 | 0.90 | 0.79 |
| False alarm rate (readings) | 8% | 12% | 21% |
| Missed ignitions | 0 of 11 | 0 of 11 | 0 of 11 |

![Scores and differences](figures/comparison_metrics.png)
![ROC and precision-recall curves](figures/comparison_curves.png)

## The five questions

**1. Which model performs better?** Neither, on accuracy. They give the same alarm on 96% of readings.

**2. Which detects the danger earlier?** XGBoost, but only just. It warned first in 40 of 56 ignitions, usually by about 3 seconds. In 39 of the 56, the two warnings came within 15 seconds of each other. In a few cells XGBoost's first warning was much earlier. That is not always a benefit, because a warning more than 180 s ahead counts as a false alarm here.

![Warning time for each ignition](figures/comparison_lead_time.png)

**3. Which gives fewer false alarms?** They are level: 11% and 12% of readings. The LSTM's alarm is steadier. XGBoost's score can jump from second to second, so its alarm switches off and on more often.

![The two experiments where they differ most](figures/comparison_disagreements.png)

**4. Which is more suitable for deployment?** XGBoost suits our dashboard better, because it is easy to install and explains each prediction. If the sensor is noisy, the LSTM has an advantage. A real product would need far more testing before using either.

![Effect of sensor noise](figures/comparison_noise.png)

With no added noise, XGBoost has fewer false alarms on these folds. From about 0.5 °C of noise, the LSTM does. The extra harm to XGBoost at 0.5 °C is larger by 2.7 to 5.9 points, so it is not luck. **The noise is simulated,** and the test set was not used for this.

**5. What computing power do they need?** Both run easily on a laptop, with no graphics card. Measured on an Intel Core i5-13450HX:

| | XGBoost | LSTM |
|---|---|---|
| Time for one prediction | 15 ms | 19 ms |
| Memory while running | 292 MB | 293 MB |
| Saved model | 220 KB | 38 KB |
| Library to install | 59 MB | 610 MB |
| Training the final model | 0.2 s | 20 s |
| Tuning | About 1 minute | About 35 minutes |

New readings arrive once per second, so both are more than 50 times faster than needed.

**Update, 29 December 2026:** these numbers were measured with the LSTM running in PyTorch. The app now needs PyTorch only for training. The LSTM predicts in NumPy, with the same answers. One prediction takes about 58 ms, against 19 ms with PyTorch when both are measured again under the same conditions. That is slower, but still about 17 times faster than needed. For using the models, the 610 MB library is no longer needed. For training, the table still holds.

## Where both models struggle

- **Hot cells that were saved.** Eight saved cells passed 170 °C. After the hottest moment, their alarm typically stayed on for 2.5 minutes with XGBoost and 3 minutes with the LSTM, and for almost 8 minutes in the slowest case. In the 11 cooler cells it cleared within seconds. Surface temperature alone does not show clearly when a very hot cell has become safe.
- **Every alarm did clear in the end.** Both models' alarms cleared in all 19 saved cells. The temperature alarm cleared in only 13 of them before the recording ended. These cooling figures use the full recordings (`evaluation/cooling_check.py`). The other scores leave out the last 180 s of each saved cell, because nobody knows what would have happened next.
- **Alarms in saved cells.** 17 of 19 had an alarm from XGBoost and 16 of 19 from the LSTM. Most were on course to ignite until the heater was switched off.
- **When the models disagree, neither is reliably right.** XGBoost was right 58% of the time. Most disagreements happen between 135 and 178 °C.

## What we cannot claim

- **"No missed ignitions" is not a guarantee.** With 0 misses in 56, the true miss rate could still be as high as about 5%.
- **"Equally accurate" means we found no difference.** With 75 experiments, a small real difference could stay hidden.
- **Lab results only.** All tests used single cells and the same kind of heater, not battery packs or cars.

## How to run it

After both models are trained and evaluated:

```powershell
python evaluation/compare.py
python evaluation/noise_test.py
python evaluation/cooling_check.py
python evaluation/benchmark.py
python evaluation/comparison_plots.py
python -m pytest tests
```

| File | Purpose |
|---|---|
| `evaluation/compare.py` | Scores, differences and disagreements |
| `evaluation/noise_test.py` | Same simulated noise for both models |
| `evaluation/cooling_check.py` | How long alarms stay on while a saved cell cools |
| `evaluation/benchmark.py` | Speed, memory and size |
| `evaluation/comparison_plots.py` | Five charts |
| `evaluation/comparison/` | Every table, including one row per experiment |
