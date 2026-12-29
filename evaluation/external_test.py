"""Try both finished models on data from two other laboratories.

Run from the project folder, after data_preparation/build_external_data.py:
    python evaluation/external_test.py

The models and their alarm levels are used as they are. Do not tune anything on these results:
then the data would no longer be an independent test.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lstm_model import predict as lstm  # noqa: E402
from xgboost_model import predict as xgboost  # noqa: E402

DATA = ROOT / "datasets/external"
OUT = ROOT / "evaluation/comparison"
MODELS = {"xgboost": xgboost, "lstm": lstm}


def first(status: pd.Series, levels: set) -> int | None:
    on = status.isin(levels)
    return int(on.idxmax()) if on.any() else None


def test_file(about) -> list[dict]:
    temperature = pd.read_csv(DATA / about.file)["temperature_c"]
    rows = []
    for name, model in MODELS.items():
        series = model.predict_series(temperature.tolist())
        status = series["status"].dropna()
        warning, critical = first(status, {"Warning", "Critical"}), first(status, {"Critical"})
        row = {"file": about.file, "cell": about.cell, "model": name, "runaway_s": about.runaway_s,
               "first_warning_s": warning, "first_critical_s": critical,
               "highest_risk_score": round(100 * series["probability_180s"].max(), 1),
               "readings": len(status), "alarm_readings": int((status != "Safe").sum())}
        if pd.notna(about.runaway_s):
            left = about.runaway_s - status.index
            row |= {"warning_lead_s": None if warning is None else about.runaway_s - warning,
                    "critical_lead_s": None if critical is None else about.runaway_s - critical,
                    "alarm_readings_within_180s": int(((status != "Safe") & (left <= 180)).sum())}
        rows.append(row)
    return rows


def summarise(table: pd.DataFrame) -> dict:
    """Sheffield only. The driving cell is a single case, so averages would say nothing."""
    out = {}
    for name, rows in table[table["file"].str.startswith("sheffield")].groupby("model"):
        out[name] = {
            "tests": len(rows),
            "tests_with_alarm_before_runaway": int(rows["first_warning_s"].notna().sum()),
            "median_warning_lead_s": float(rows["warning_lead_s"].median()),
            "median_critical_lead_s": float(rows["critical_lead_s"].median()),
            "shortest_critical_lead_s": float(rows["critical_lead_s"].min()),
            "first_critical_within_60s": int((rows["critical_lead_s"] <= 60).sum()),
            "share_of_alarm_readings_within_180s": float(rows["alarm_readings_within_180s"].sum()
                                                         / rows["alarm_readings"].sum()),
        }
    return out


if __name__ == "__main__":
    index = pd.read_csv(DATA / "index.csv")
    table = pd.DataFrame([row for about in index.itertuples() for row in test_file(about)])
    whole = [c for c in table if c.endswith("_s")]
    table[whole] = table[whole].astype("Int64")
    summary = summarise(table)
    table.to_csv(OUT / "external_test.csv", index=False)
    (OUT / "external_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(table[table["file"].str.startswith("driving")].drop(columns="cell").to_string(index=False))
