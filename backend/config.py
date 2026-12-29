"""Settings for the backend, in one place."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATABASE_FILE = Path(os.environ.get("THERMAL_HISTORY_DB", ROOT / "backend/database/history.db"))
READINGS_FILE = ROOT / "datasets/cleaned/nist_timeseries_clean.csv"
METRICS_DIR = ROOT / "evaluation/metrics"
COMPARISON_DIR = ROOT / "evaluation/comparison"
DASHBOARD_DIR = ROOT / "frontend/dist"                # made by run.py, or by "npm run build"

HOST, PORT = "127.0.0.1", 8000        # this computer only, not the network
FRONTEND_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]      # the dashboard while developing it

MIN_READINGS = 45                     # 41 for the first prediction, plus 4 to confirm an alarm
MAX_READINGS = 10_000                 # almost three hours at one reading per second
MAX_CSV_BYTES = 5_000_000
MAX_LIVE_READINGS = 1_800             # 30 minutes of the simulated vehicle
CLEAR_AFTER_S = 30                    # an alert stays on until the model has been calmer for this long

MAIN_MODEL = "xgboost"                # gives the overall score; the LSTM takes over if it is unavailable
DISCLAIMER = ("College research prototype, tested only on single cells heated in a lab. "
              "Do not use it for real safety decisions.")
