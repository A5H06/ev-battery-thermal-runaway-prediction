"""Turn the two external datasets into CSV files that the Data upload page accepts.

Run from the project folder:
    python data_preparation/build_external_data.py

    datasets/raw/sheffield, datasets/raw/clausthal   originals, never changed
    datasets/external/                               the files made here

Measured values are copied as they are. Nothing is filled in or smoothed. The recordings stop just
before thermal runaway, like our NIST recordings. These files are for testing only, never for training.
"""
import io
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets/raw"
OUT = ROOT / "datasets/external"
SENSOR_FAILED = {"250129-003"}      # reads about 8 °C all the time, although the cell burned
HEATER_START_S = 120                # the sensor sits near the heating wire, so it jumps when the heater starts
SHEFFIELD_JUMP = 10.0               # °C in one second. Smaller jumps also occur as sensor noise
CLAUSTHAL_JUMP = 2.0                # °C in one second, the rule we used for NIST


def first_jump(temperature: pd.Series, jump: float, after: int = 0) -> int | None:
    """Position of the first second in which the temperature rises by `jump` or more. Drops are sensor faults here."""
    found = temperature.diff().ge(jump) & (temperature.index >= after)
    return int(found.idxmax()) if found.any() else None


def sheffield() -> dict[str, tuple[pd.DataFrame, dict]]:
    """27 LFP cells, heated at constant power until thermal runaway."""
    files = {}
    for path in sorted((RAW / "sheffield").glob("*.csv")):
        if path.stem in SENSOR_FAILED:
            continue
        raw = pd.read_csv(path)
        table = pd.DataFrame({"time_s": raw["Time (s)"], "temperature_c": raw["Cell Temperature (degC)"]})
        runaway = first_jump(table["temperature_c"], SHEFFIELD_JUMP, after=HEATER_START_S)
        cell = "26650 LFP" if path.stem.startswith("2411") else "18650 LFP"
        files[f"sheffield_{path.stem}.csv"] = table.iloc[:runaway], {"cell": cell, "runaway_s": runaway}
    return files


def clausthal() -> dict[str, tuple[pd.DataFrame, dict]]:
    """Two 46 Ah pouch cells in a driving cycle, while a heater warms them. Only the evenly heated one ran away."""
    files = {}
    for name in ("Uniform", "Local"):
        # Only the CSV is read. The archive also holds a pickle file, which could run code when opened.
        with zipfile.ZipFile(RAW / f"clausthal/{name}ThermalFault.zip") as archive:
            raw = pd.read_csv(io.BytesIO(archive.read(f"{name}ThermalFault/ThermalFault{name}.csv")), sep=";")
        # Temperature was logged once per second, voltage and current ten times. Second 1 is missing, so start at 2.
        raw = raw.dropna(subset=["t_s", "T_1_C"]).iloc[1:].reset_index(drop=True)
        runaway = first_jump(raw["T_1_C"], CLAUSTHAL_JUMP)
        # T_1 is the sensor used in the original study. T_3 was the hottest one on the cell that ran away.
        sensors = {"": "T_1_C", "_hottest_sensor": "T_3_C"} if name == "Uniform" else {"": "T_1_C"}
        for ending, sensor in sensors.items():
            table = pd.DataFrame({"time_s": raw["t_s"].round() - 2, "temperature_c": raw[sensor],
                                  "voltage_v": raw["U_meas_V"], "current_a": raw["I_meas_A"]})
            files[f"driving_cell_{name.lower()}_heating{ending}.csv"] = (
                table.iloc[:runaway], {"cell": "46 Ah pouch", "runaway_s": runaway})
    return files

def build() -> dict[str, tuple[pd.DataFrame, dict]]:
    files = sheffield() | clausthal()
    for name, (table, _) in files.items():
        times = table["time_s"].diff().iloc[1:]
        if table["temperature_c"].isna().any() or not times.eq(1).all():
            raise ValueError(f"{name}: a second is missing")
    return files


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    index = []
    for name, (table, about) in build().items():
        table.astype({"time_s": int}).to_csv(OUT / name, index=False)
        index.append({"file": name, **about, "rows": len(table), "start_c": table["temperature_c"].iloc[0],
                      "highest_c": table["temperature_c"].max()})
    index = pd.DataFrame(index).astype({"runaway_s": "Int64"})
    index.to_csv(OUT / "index.csv", index=False)
    print(index.round(1).to_string(index=False))
