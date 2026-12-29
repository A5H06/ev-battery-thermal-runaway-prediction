# Phase 8: The backend

The backend is a small web service. The dashboard sends it temperature readings, and it sends back a risk score, an alert and an explanation. It runs only on your own computer.

## Start it

To start everything, including the dashboard, use `python run.py` ([Phase 10](phase10_integration_testing.md)). To start only the backend, open a terminal in the project folder. The first command is needed only once.

```powershell
python -m pip install -r backend/requirements.txt
```

```powershell
python backend/main.py
```

Wait for `Application startup complete`, then open <http://127.0.0.1:8000/docs>. This page lists every endpoint and lets you try each one with **Try it out**. The page itself needs an internet connection, but the backend does not. Press `Ctrl+C` in the terminal to stop.

In VS Code, use **Terminal > New Terminal** and the same commands. Colab is not needed for this phase.

## Endpoints

| Endpoint | What it does |
|---|---|
| `GET /health` | Shows whether each model and the history work |
| `POST /predict/xgboost` | Prediction from XGBoost |
| `POST /predict/lstm` | Prediction from the LSTM |
| `POST /predict/compare` | Predictions from both, side by side |
| `GET /history` | Earlier predictions, newest first |
| `GET /model-info` | Settings, inputs, calibration and limits |
| `GET /model-comparison` | Phase 7 results, for the comparison page |
| `POST /data/check-csv` | Checks and previews a CSV file |
| `GET /samples`, `GET /samples/{id}` | Three real lab recordings and one simulated one, each labelled |
| `GET /vehicle`, `POST /vehicle/connect`, `/control`, `/disconnect` | The [simulated vehicle](simulated_vehicle.md), added after Phase 10 |

The first six are in the project brief. The others are for the dashboard in Phase 9.

## Try a prediction

With the backend running, open a second terminal:

```powershell
$sample = Invoke-RestMethod http://127.0.0.1:8000/samples/exp10
```

```powershell
$body = @{ battery_id = "test"; source = "sample"; readings = $sample.readings } | ConvertTo-Json -Depth 4
```

```powershell
(Invoke-RestMethod http://127.0.0.1:8000/predict/compare -Method Post -Body $body -ContentType "application/json").overall
```

The answer is `Critical` with a risk score of 98.8. This cell ignited one second after the recording ends.

## What you send

At least 45 temperature readings in °C, exactly one per second, oldest first. The first prediction needs 41 readings, and 4 more confirm that an alarm is not a single odd value.

**Voltage, current and internal resistance are optional.** They are shown on the dashboard, but the models do not use them, because the NIST data did not include them. The answer says so whenever they are sent.

`source` says where the readings come from: `sample`, `csv`, `simulated` or `manual` (the default). Every prediction is saved to the history unless you send `"save_to_history": false`, which the dashboard does when it looks back at an earlier second.

**CSV files** need a column called `temperature_c`. Similar names such as `Temperature (°C)` also work. `time_s`, `voltage_v`, `current_a` and `internal_resistance_mohm` are optional.

Bad data is refused with a reason, never repaired. Examples are gaps in time, missing values, text instead of numbers, and time in minutes.

## What comes back

- **`risk_score`**: the model's estimated chance of ignition within 180 seconds, from 0 to 100.
- **`status`**: what the model says about the latest second.
- **`alert`**: a steadier version of `status`, explained below.
- **`contributions`**: SHAP values for XGBoost, showing what raised or lowered the risk.
- **`overall`**: the main result. It comes from XGBoost, or from the LSTM if XGBoost is unavailable.

| Alert | Meaning |
|---|---|
| Safe | Low risk of ignition within 3 minutes |
| Warning | Raised risk of ignition within 3 minutes |
| Critical | Raised risk of ignition within 1 minute |

### Why the alert is steadier than the model

XGBoost's alarm can switch off and on within seconds. The alert goes up at once, but comes down only after the model has stayed lower for 30 seconds. It never hides or delays an alarm.

| Held-out readings from 75 experiments | Separate alarms per experiment | False alarm rate |
|---|---|---|
| XGBoost | 2.6 | 9% |
| XGBoost with the 30-second rule | 1.3 | 14% |
| LSTM | 1.4 | 11% |
| LSTM with the 30-second rule | 1.1 | 13% |

The price is that each alarm lasts longer, so more readings count as false alarms. We picked 30 seconds after seeing these numbers, so they are slightly optimistic. The models are unchanged. Change `CLEAR_AFTER_S` in `backend/config.py` for a different balance.

These rates count an alarm only after 5 seconds in a row, so they differ slightly from the 11% and 12% in Phase 7.

## If something is missing

| Problem | What happens |
|---|---|
| One model is missing or damaged | The other one keeps working. `/health` says `degraded` and gives the reason |
| Both models are missing | Predictions return error 503 with the reasons. History still works |
| The history file is damaged | Predictions still work, and the answer says that it was not saved |

After fixing a model, restart the backend.

## How it is built

```
backend/
  main.py          starts the service
  config.py        all settings
  routes/          the web addresses, and the finished dashboard
  schemas/         what is accepted and returned
  services/        loading models, predicting, alerts, CSV files, samples
  database/        SQLite history
```

Each model keeps its own preprocessing in `xgboost_model/predict.py` and `lstm_model/predict.py`. The backend passes both the same temperatures and never touches their features, so the two pipelines cannot be mixed up.

The history is stored in `backend/database/history.db`. It keeps one summary row per prediction, not the readings.

## What was tested

These are the Phase 8 checks. [Phase 10](phase10_integration_testing.md) tests the whole system.

- All endpoints, bad requests, bad CSV files, a missing model and a damaged history (`tests/test_backend.py`).
- The answers are identical to using each model on its own.
- The real server with a deleted model file, damaged model files and PyTorch blocked.
- 60 requests, 12 at a time: all answers correct. One 10-minute recording took about 0.14 s.

## Limits

- **Not for real vehicles.** The models were tested only on single cells in a lab.
- **No login or encryption.** This is fine on your own computer, but do not put it on the internet as it is.
- **Not a live connection.** Readings are sent in one batch. Nothing is connected to a car.
