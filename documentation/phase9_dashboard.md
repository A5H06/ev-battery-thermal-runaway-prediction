# Phase 9: The dashboard

The dashboard is a website that runs on your own computer. It sends battery readings to the backend from Phase 8 and shows the risk, the alerts and the reasons.

**Nothing is connected to a vehicle.** You replay a recording, and a banner at the top of the page says what kind of data it is. The [Simulated vehicle](simulated_vehicle.md) page was added later and has its own banner.

## Start it

In the project folder:

```powershell
python run.py
```

This starts the models, the backend and the dashboard, and opens <http://127.0.0.1:8000>. [Phase 10](phase10_integration_testing.md) lists what to install first. Press `Ctrl+C` to stop.

### Only if you change the dashboard's code

This way shows every change at once. You need two terminals that both stay open. In VS Code, use **Terminal > New Terminal** twice.

**Terminal 1, the backend.** In the project folder:

```powershell
python backend/main.py
```

**Terminal 2, the dashboard.** In the project folder:

```powershell
cd frontend
```

Only the first time, to download the packages:

```powershell
npm.cmd install
```

```powershell
npm.cmd run dev
```

Then open <http://127.0.0.1:5173> and choose a recording. Press `Ctrl+C` in each terminal to stop.

We write `npm.cmd` instead of `npm` because PowerShell blocks plain `npm` with its default settings ("running scripts is disabled on this system").

## The eight pages

| Page | What it shows |
|---|---|
| Dashboard | Alert, risk score, temperature, heating rate, voltage, current and resistance |
| Battery analytics | Each measurement over time, and the heating trends that XGBoost uses |
| AI prediction | Both models side by side, how often such scores came true in the lab, and SHAP reasons for XGBoost |
| Model comparison | The Phase 7 results, and how the two models differ on your recording |
| Alert centre | The current alert, every change during the recording, and earlier alerts |
| Data upload | Checks a CSV file, shows the first rows and runs both models |
| Prediction history | Earlier predictions with time, model outputs and risk scores |
| Simulated vehicle | How live data from a car could look. [Every value is invented](simulated_vehicle.md) |

## The recordings

| Recording | Label on screen | What happens |
|---|---|---|
| Cell that ignited | SAMPLE DATA | Safe, then Warning, then Critical |
| Cell that was saved | SAMPLE DATA | The heater is switched off and the cell cools down |
| Difficult case | SAMPLE DATA | Reaches 177 °C without igniting, so it causes alerts |
| Simulated battery | SIMULATED DATA | Invented values, including voltage, current and resistance |
| Your own CSV file | UPLOADED FILE | Whatever you upload |

The first three are real NIST lab recordings from the test set, which the final models were not trained on. They contain temperature only, so voltage, current and resistance say "Not measured".

On the Data upload page, click a sample card to run both models. The Dashboard then opens with the result.

For a presentation, [demo_files](../demo_files/README.md) has five CSV files to upload, with what each one shows.

## Replay

Press **Replay** to watch a recording as if it were happening, at 10 to 120 times normal speed. You can also drag the slider. At every second, the models use only the readings up to that point, so the replay never looks into the future.

The first 40 seconds say "Collecting data", because a prediction needs 41 readings.

## How to read the risk

- **The big word in the dial is the alert:** Safe, Warning or Critical. Look at this first. The ring around it shows the risk score, and the small white line marks where Warning starts.
- **Risk score:** the model's estimated chance of ignition within 3 minutes, from 0 to 100. The exact number is below the dial.
- **Warning** comes from the 3-minute chance. **Critical** comes from a separate 1-minute chance.
- **The alarm levels are low on purpose,** because missing an ignition is worse than a false alarm. For XGBoost, Warning starts at 19.6% and Critical at 8.2%. An alert can therefore be Critical while the risk score still looks low.
- **"How often that came true in the lab"** is the check on the model's own estimate. For example, when XGBoost scored 80 to 100, ignition followed within 3 minutes in 90.2% of the lab readings.
- **An alert clears after 30 seconds of lower risk,** as explained in [Phase 8](phase8_backend.md).

## If something goes wrong

| Problem | What to do |
|---|---|
| "The backend is not running" | Run `python run.py`. The page reconnects by itself |
| You opened `frontend/index.html` directly | That file cannot run on its own. Use `python run.py` |
| "Port 5173 is already in use" | The dashboard is already running in another terminal. Use that one, or stop it first |
| "The running backend is older than this page" | Stop the backend with `Ctrl+C` and start it again |
| One model is unavailable | The other keeps working, and the page shows the reason |
| "Something went wrong on this page" | Press **Start again**. Saved predictions are kept |

## How it is built

```
frontend/
  package.json       packages and commands
  index.html         the page that loads the app
  vite.config.js     address and port
  src/
    main.jsx         starts the app
    App.jsx          menu, data label and error messages
    RunContext.jsx   the chosen recording and the replay
    api.js           every request to the backend
    helpers.js       small calculations, tested in helpers.test.js
    styles.css       colours and layout
    components/      gauge, charts, tables and the replay bar
    pages/           one file for each page
```

It uses React, Vite, Recharts for the charts and Lucide for the icons. The models run only in the backend, so the dashboard cannot change a prediction.

## What was tested

- 10 automatic tests for the calculations: `npm.cmd test` in the `frontend` folder.
- The Python tests for the whole project: `python -m pytest tests` in the project folder.
- A clean install in an empty folder, then the tests and a final build.
- Every page at computer, tablet and phone size, in one browser.
- Each model missing, and the backend stopped and started again while the page was open.
- Bad files: empty, too short, text instead of numbers, and gaps in time. All were refused with a reason.
- A file with 10,000 rows, which took 0.7 seconds.

## Limits

- **A college prototype.** The models were tested only on single cells heated in a lab. Do not use it for real safety decisions.
- **Not live.** The Simulated vehicle page is a simulation. A real connection would need [new work, new models and new testing](simulated_vehicle.md).
- **No login.** Keep it on your own computer.
- **Tested in one browser,** which is based on Chromium, like Chrome and Edge. Firefox and Safari were not tried.
