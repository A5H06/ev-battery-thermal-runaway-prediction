# Phase 10: Integration and testing

One command now starts the whole project: both models, the backend and the dashboard.

```powershell
python run.py
```

## Set up a new computer

You need two programs:

- **Python.** We tested version 3.14. The packages need at least 3.12.
- **[Node.js](https://nodejs.org).** We tested version 24. It builds the dashboard.

Then open a terminal in the project folder. In VS Code, use **Terminal > New Terminal**.

**1. Install the Python packages.** Needed once, about 350 MB:

```powershell
python -m pip install -r backend/requirements.txt
```

**2. Start the project:**

```powershell
python run.py
```

The first start also downloads the dashboard's packages and builds it. Your browser then opens <http://127.0.0.1:8000>. Press `Ctrl+C` in the terminal to stop.

**Only for training, notebooks and tests,** install the other packages too:

```powershell
python -m pip install -r backend/requirements.txt -r requirements.txt
```

Google Colab is for training the models only. The dashboard runs on your own computer.

## What run.py does

1. Checks that the Python packages are there.
2. Checks that the port is free. If the project is already running, it opens that one.
3. Builds the dashboard, but only if its code has changed.
4. Loads both models, starts the backend and opens the browser.

The backend also serves the dashboard, so there is one address and one terminal.

| Option | Use |
|---|---|
| `python run.py --port 8001` | Port 8000 is taken by another program |
| `python run.py --no-browser` | Do not open the browser |

## Results of the final testing

These are the nine points from the project brief.

| Test | Result |
|---|---|
| 1. XGBoost on its own | Passed. All 15 test recordings give the predictions reported in Phase 5 |
| 2. LSTM on its own | Passed. All 15 test recordings give the predictions reported in Phase 6 |
| 3. Both together | Passed. Each model answers exactly as it does alone |
| 4. CSV uploads | Passed. An uploaded recording gives the same answer as the original |
| 5. Missing and invalid values | Passed. All are refused with a reason, and the program keeps working |
| 6. Dashboard | Passed. See below |
| 7. Same predictions as the standalone models | Passed. 252 numbers read from the screen, all equal after rounding |
| 8. Clean environment | Passed, after fixing the XGBoost version described below |
| 9. Commands | Listed above. Each was run on our computer |

**Automatic tests:** 225 for Python and 10 for the dashboard. All pass. 79 of them were added after the clean environment test below: 2 for predicting without PyTorch, 6 for the [demo files](../demo_files/README.md), 33 for the [data from other laboratories](external_datasets.md) and 38 for the [simulated vehicle](simulated_vehicle.md). `tests/test_system.py` is new: it starts the real program with `run.py` and uses it over HTTP, as a browser does.

**In the browser, we also checked:**

- The numbers for 6 recordings at 7 moments each: 3 samples and 3 uploaded files.
- Both models missing: the page says why and shows no score.
- The backend stopped while the page was open: the page says so, and reconnects within 10 seconds after a restart.

**Clean environment:** a copy of the project in a new folder, with a new Python environment and nothing built. The setup commands above worked, and all Python tests passed there too.

## Problems found and fixed

| Problem | Fix |
|---|---|
| The newest XGBoost (3.5.0) was blocked by Windows Smart App Control, so a new installation had no XGBoost model | `backend/requirements.txt` now lists the exact versions we tested. Version 3.4.1 is allowed |
| The message blamed the model file when a package was blocked | It now says that the package could not start |
| An old error stayed on the page after the models came back | It disappears |
| A CSV row with too many values was called "not readable" | The message now says that some rows do not fit the column names |

Keep Smart App Control on. If it blocks a package, use the versions in `backend/requirements.txt`.

**Update, 29 December 2026: the app no longer needs PyTorch.** Smart App Control suddenly blocked PyTorch for most of a day and then allowed it again, although its files had not changed. Without PyTorch, the LSTM was unavailable. The LSTM's predictions now run in NumPy (`lstm_model/network.py`) with the same trained numbers and the same answers. PyTorch is needed only to train the LSTM.

## Run the tests yourself

```powershell
python -m pytest tests
```

This takes less than a minute. The tests use a temporary history, so yours is not changed. For the dashboard's own tests:

```powershell
npm.cmd --prefix frontend test
```

## Limits

- **Tested on one Windows computer** and in one browser, which is based on Chromium like Chrome and Edge. Run the setup on your friend's computer before the presentation.
- **Not tested on Mac, Linux or Colab.**
- **Testing shows that the software works, not that a battery is safe.** The models know only single cells heated in a lab. The limits from Phase 7 still apply.
