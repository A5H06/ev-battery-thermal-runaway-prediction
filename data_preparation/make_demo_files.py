"""Make the CSV files for the demonstration, in demo_files/.

Run from the project folder:
    python data_preparation/make_demo_files.py

The lab files are real NIST recordings from the test set, so no model was trained on them.
The file with "simulated" in its name is invented. It is never used for training or results.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
READINGS = ROOT / "datasets/cleaned/nist_timeseries_clean.csv"
DEMO = ROOT / "demo_files"
LAB_FILES = {"1_lab_cell_ignited.csv": 53, "2_lab_cell_did_not_ignite.csv": 25, "3_lab_models_disagree.csv": 59}
EMPTY_ROW = 100


def lab_recording(experiment: int) -> pd.DataFrame:
    """Everything before ignition, exactly as measured."""
    data = pd.read_csv(READINGS).query("experiment_id == @experiment and before_event")
    return data[["time_s", "surface_temp_c"]].rename(columns={"surface_temp_c": "temperature_c"})


def simulated_normal_drive() -> pd.DataFrame:
    """Ten invented minutes of calm driving: changing current, and a cell that warms from 25 to about 33 °C."""
    random = np.random.default_rng(42)
    s = np.arange(600)
    current = -18 - 10 * np.sin(s / 35) - 5 * np.sin(s / 11)              # negative means discharging
    resistance = 24 - 0.003 * s
    return pd.DataFrame({
        "time_s": s,
        "temperature_c": 25 + 9 * (1 - np.exp(-s / 300)) + random.normal(0, 0.03, len(s)),
        "voltage_v": 4.05 - 0.0003 * s + current * resistance / 1000 / 5,  # five cells share the current
        "current_a": current,
        "internal_resistance_mohm": resistance}).round(2)


def file_with_an_empty_value() -> pd.DataFrame:
    """The first file with one temperature missing, to show that bad data is refused."""
    table = lab_recording(LAB_FILES["1_lab_cell_ignited.csv"]).reset_index(drop=True)
    table.loc[EMPTY_ROW - 1, "temperature_c"] = None
    return table


def make_files() -> dict[str, pd.DataFrame]:
    files = {name: lab_recording(experiment) for name, experiment in LAB_FILES.items()}
    files["4_simulated_normal_drive.csv"] = simulated_normal_drive()
    files["5_bad_file_empty_value.csv"] = file_with_an_empty_value()
    return files


if __name__ == "__main__":
    DEMO.mkdir(exist_ok=True)
    for name, table in make_files().items():
        table.to_csv(DEMO / name, index=False)
        print(f"{name}: {len(table)} rows, highest {table['temperature_c'].max():.1f} °C")
