# Early Thermal Runaway Prediction for EV Batteries

A battery cell that gets too hot can start heating itself until it catches fire. This is called **thermal runaway**. This college project uses two machine learning models, **XGBoost** and an **LSTM**, to warn a few minutes before that happens.

The models read a cell's surface temperature once per second and estimate the chance that it will ignite within the next 3 minutes. A dashboard shows the result as **Safe**, **Warning** or **Critical**.

![The dashboard at the end of a real lab recording. Both models say Critical.](documentation/figures/dashboard.jpg)

> **This is a college prototype.** It was tested only on recordings of single cells heated in laboratories, not on battery packs or cars. Do not use it for real safety decisions, and do not heat, open or damage a battery to try it.

## Contents

- [Results](#results)
- [How it works](#how-it-works)
- [Set it up](#set-it-up)
- [Try it](#try-it)
- [If something goes wrong](#if-something-goes-wrong)
- [Train the models again](#train-the-models-again)
- [Run the tests](#run-the-tests)
- [Project folders](#project-folders)
- [Limits](#limits)
- [Data sources and credits](#data-sources-and-credits)

## Results

Measured on 75 lab experiments from NIST. In 56 of them the cell ignited, and in 19 it did not. Each experiment was scored by models that had not been trained on it.

| | XGBoost | LSTM | Simple temperature alarm |
|---|---|---|---|
| Ignitions missed | 0 of 56 | 0 of 56 | 0 of 56 |
| Typical warning before ignition | 199 s | 192 s | 210 s |
| False alarm rate (readings) | 11% | 12% | 23% |
| Precision | 0.67 | 0.65 | 0.50 |
| Recall | 0.94 | 0.93 | 0.96 |
| F1 | 0.78 | 0.77 | 0.66 |
| ROC-AUC | 0.97 | 0.97 | 0.91 |

- **The two models are equally accurate on this data.** The differences between them are small enough to be luck.
- **Both give about half as many false alarms** as the simple temperature alarm. They do not catch more ignitions.
- **An alarm does not mean that ignition is certain.** Most of the 19 cells that did not ignite also caused an alarm: 17 with XGBoost and 16 with the LSTM. Most of them were on course to ignite until the heater was switched off.
- **XGBoost is the main model,** because it can explain each prediction. The LSTM is the second opinion. Its alarm is steadier and copes better with a noisy sensor.
- Four of the five groups of experiments also helped to choose the settings, so these scores are slightly optimistic.

[The full comparison](documentation/phase7_comparison.md) has the test set results, the charts and how sure we can be.

## How it works

```
        Temperature, once per second
                     |
                  Checks
             ________|________
            |                 |
         XGBoost             LSTM
     temperature and       the last 60
      heating rate        temperatures
            |_________________|
                     |
                Alert rules
                     |
                 Dashboard
```

1. **Checks:** missing values, text and gaps in time are refused with a reason. Nothing is filled in.
2. **Models:** each one estimates the chance of ignition within 3 minutes and within 1 minute. The first estimate needs 41 readings.
3. **Alert rules:** an alarm counts only after 5 readings in a row. This avoids alarms from a single odd value.
4. **Dashboard:** shows the alert, the risk score from 0 to 100, charts, and the reasons for XGBoost's prediction.

**Built with** Python, XGBoost, PyTorch (for training the LSTM), NumPy, FastAPI, SQLite, React, Vite and Recharts.

## Set it up

The commands are for Windows PowerShell, for example in the terminal of VS Code. We tested on Windows 11 only. On a Mac or on Linux, you may need `python3` instead of `python`, and `npm` instead of `npm.cmd`.

**1. Install two programs**

- **[Python](https://www.python.org/downloads/)** 3.12 or newer. We tested 3.14.
- **[Node.js](https://nodejs.org)**. We tested version 24. It builds the dashboard.

**2. Get the project**

With [Git](https://git-scm.com):

```powershell
git clone https://github.com/A5H06/ev-battery-thermal-runaway-prediction.git
```

```powershell
cd ev-battery-thermal-runaway-prediction
```

Without Git, click **Code > Download ZIP** at the top of the GitHub page. Unpack the file and open a terminal in that folder.

**3. Install the Python packages**

Needed once, about 350 MB:

```powershell
python -m pip install -r backend/requirements.txt
```

**4. Start it**

```powershell
python run.py
```

The first start also downloads the dashboard's packages and builds it, which can take a few minutes. Your browser then opens <http://127.0.0.1:8000>. Press `Ctrl+C` in the terminal to stop.

The trained models are included, so you do not need to train anything.

| Option | Use |
|---|---|
| `python run.py --port 8001` | Port 8000 is taken by another program |
| `python run.py --no-browser` | Do not open the browser |

## Try it

**With a sample.** Open **Data upload** and click a sample card. The Dashboard then opens with the result. Press **Replay** to watch the recording from the start.

**With a file.** On the same page, choose a file from [demo_files](demo_files/README.md). That folder explains what each file shows.

**With your own CSV file.** It needs:

- a column named `temperature_c`, in °C
- one row per second, with no gaps
- 45 to 10,000 rows

`time_s`, `voltage_v`, `current_a` and `internal_resistance_mohm` are optional. The dashboard shows them, but the models use only the temperature.

**Simulated vehicle.** This page shows how live data from a car could look. No car is connected, and [every value on it is invented](documentation/simulated_vehicle.md).

The backend also has a page where you can try each request: <http://127.0.0.1:8000/docs>.

## If something goes wrong

| Problem | What to do |
|---|---|
| "Missing Python packages" | Run step 3 again. Use the same `python` for both commands |
| "Node.js was not found" | Install Node.js, then open a new terminal |
| "Port 8000 is used by another program" | Run `python run.py --port 8001` |
| "The backend is not running" | Run `python run.py` again. The page reconnects by itself |
| One model is unavailable: "A Python package is missing or blocked" | Run step 3 again. If that does not help, Windows Smart App Control may be blocking the package. Keep that protection on. The other model keeps working, or you can use another computer |

## Train the models again

This is optional. It replaces the saved models and results. Install the extra packages first:

```powershell
python -m pip install -r backend/requirements.txt -r requirements.txt
```

**XGBoost,** about a minute:

```powershell
python xgboost_model/train.py
```

```powershell
python xgboost_model/evaluate.py
```

**LSTM,** two to five minutes. Only this part needs PyTorch, about 610 MB:

```powershell
python -m pip install -r lstm_model/requirements.txt
```

```powershell
python lstm_model/train.py
```

```powershell
python lstm_model/evaluate.py --final
```

The notebooks [xgboost_model/training.ipynb](xgboost_model/training.ipynb) and [lstm_model/training.ipynb](lstm_model/training.ipynb) explain each step with charts.

## Run the tests

There are 225 tests for Python and 10 for the dashboard. The Python tests need the extra packages from the section above.

```powershell
python -m pytest tests
```

Start the project once before the dashboard's tests, because that downloads its packages:

```powershell
npm.cmd --prefix frontend test
```

One test compares our LSTM predictions with PyTorch. It is skipped if PyTorch is missing or blocked.

## Project folders

```
run.py               starts everything
backend/             FastAPI server: checks, predictions, alerts, history
frontend/            React dashboard
xgboost_model/       XGBoost: training, evaluation, saved model
lstm_model/          LSTM: training, evaluation, saved model
data_preparation/    builds the cleaned data and the features
datasets/            raw, cleaned, processed and external data
evaluation/          comparison of the two models, and all scores
demo_files/          CSV files for a demonstration
documentation/       explanation of each phase, with charts
notebooks/           data analysis and feature engineering
tests/               automatic tests
```

| Read more | |
|---|---|
| [Choosing the dataset](documentation/phase1_dataset_selection.md) | [XGBoost model](documentation/phase5_xgboost.md) |
| [Building the dataset](documentation/phase2_nist_dataset.md) | [LSTM model](documentation/phase6_lstm.md) |
| [Data analysis](documentation/phase3_data_analysis.md) | [Model comparison](documentation/phase7_comparison.md) |
| [Features](documentation/phase4_feature_engineering.md) | [Backend](documentation/phase8_backend.md) |
| [Data from other laboratories](documentation/external_datasets.md) | [Dashboard](documentation/phase9_dashboard.md) |
| [Simulated vehicle](documentation/simulated_vehicle.md) | [Integration and testing](documentation/phase10_integration_testing.md) |

## Limits

- **Small cells, one kind of heating.** The models learned from single 18650 and 21700 cells warmed by a heating pad.
- **They do not carry over to other batteries yet.** On cells with another chemistry, the alarms came far too early. On a large 46 Ah cell, both models missed the runaway with the usual sensor. See [the test](documentation/external_datasets.md).
- **Temperature only.** The NIST data has no voltage, current or resistance, so the models cannot use them.
- **Not ready for a car.** By their published codes, two EVs report at most 127 °C. In our test recordings, the models first warned at 134 °C or more. When we limited those recordings to 127 °C, both models missed all 11 ignitions.
- **"0 missed" is not a guarantee.** With 56 ignitions, the true miss rate could still be as high as about 5%.

## Data sources and credits

| Used for | Dataset | Licence |
|---|---|---|
| Training and results | Tam, W. C. (2025). *Determination of Safe Intervention Windows for 18650 and 21700 Lithium-Ion Batteries from External Heating: Thermocouple Data*. National Institute of Standards and Technology. [doi:10.18434/mds2-4027](https://doi.org/10.18434/mds2-4027) | [NIST open licence](https://www.nist.gov/open/license) |
| Extra test only | Bugryniec, P., Lugaresi, F., Sadeghi, H., Williams, D., Wootton, M., Brown, S., Restuccia, F. (2025). *Experimental Temperature and Heat Flux Data for Constant Power Over Heating Tests of 18650 and 26650 LFP Cells*. [doi:10.15131/shef.data.29836850](https://doi.org/10.15131/shef.data.29836850) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Extra test only | Klink, J. (2024). *Measurement Dataset of Thermal Fault Emulation of a 46Ah High-Power Kokam Nano Pouch Cell via Uniform and Local Heating*. [doi:10.5281/zenodo.13903526](https://doi.org/10.5281/zenodo.13903526) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

**What we changed:** the original files are in `datasets/raw`. The files in the other `datasets` folders and in `demo_files` were made from them: we renamed columns, cut the recordings before the event, and calculated features and labels. One demo file and the "Simulated battery" sample are invented, and are labelled so. Another demo file has one value removed on purpose, to show that bad data is refused.

The outcome of each NIST experiment comes from: Tam, W. C., Fang, H., Chen, J., Wang, Q., Brown, C., Emon, M. I. S., Putorti, A. (2026). *Examining safe intervention windows for 18650 and 21700 lithium-ion batteries under heat interruption experiments*. Applied Thermal Engineering, 298, 131107. [doi:10.1016/j.applthermaleng.2026.131107](https://doi.org/10.1016/j.applthermaleng.2026.131107)

The codes behind the simulated vehicle come from [OBD-PIDs-for-HKMC-EVs](https://github.com/JejuSoul/OBD-PIDs-for-HKMC-EVs).
