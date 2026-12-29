"""Turn the raw NIST spreadsheet into named, labelled tables.

Run from the project folder:
    python data_preparation/build_nist_dataset.py

Every temperature comes from the NIST file. Nothing is simulated or filled in.

Input  (never modified)
    datasets/raw/nist/Li-ion Battery Safe Intervention Time Temperature Data.xlsx
    data_preparation/nist_experiment_metadata.csv   (copied from the paper's Appendix A)
Output
    datasets/cleaned/nist_experiments.csv           one row per experiment
    datasets/cleaned/nist_timeseries_clean.csv      every reading, with proper names
    datasets/processed/nist_early_warning.csv       pre-event readings, features, labels
"""
from pathlib import Path

import numpy as np
import pandas as pd

from features import compute_features

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "datasets/raw/nist/Li-ion Battery Safe Intervention Time Temperature Data.xlsx"
METADATA_FILE = ROOT / "data_preparation/nist_experiment_metadata.csv"
CLEANED_DIR = ROOT / "datasets/cleaned"
PROCESSED_DIR = ROOT / "datasets/processed"

HORIZON_S = 180          # main target: ignition within this many seconds
CRITICAL_S = 60          # "critical" part of the horizon
IGNITION_JUMP_C = 2.0    # a change this large in one second marks ignition
REHEAT_MARGIN_S = 10     # stop this long before the detected reheating point

CELL_INFO = {            # Table 1 of the paper
    18650: {"cathode": "NCA", "capacity_ah": 3.5},
    21700: {"cathode": "NMC", "capacity_ah": 5.0},
}


def load_raw() -> pd.DataFrame:
    """Read the sheet (one column per test) and return one row per reading."""
    # Row 1 holds names, row 2 holds units; "na" means no reading.
    wide = pd.read_excel(RAW_FILE, skiprows=[1], na_values=["na"])
    long = wide.melt(id_vars="Time", var_name="experiment_id", value_name="surface_temp_c")
    long = long.rename(columns={"Time": "time_s"})
    long["experiment_id"] = long["experiment_id"].str.removeprefix("Exp").astype(int)
    # Tests have different lengths, so shorter ones end in blank cells.
    long = long.dropna(subset=["surface_temp_c"])
    long["time_s"] = long["time_s"].astype(int)
    return long.sort_values(["experiment_id", "time_s"]).reset_index(drop=True)


def find_ignition(temp: np.ndarray) -> int | None:
    """First second at which temperature jumps up or down by IGNITION_JUMP_C.

    Downward jumps count because some cells were thrown off the sensor on ignition.
    """
    jumps = np.flatnonzero(np.abs(np.diff(temp)) >= IGNITION_JUMP_C)
    return int(jumps[0]) if len(jumps) else None


def find_reheat_start(temp: np.ndarray, burn: int) -> int:
    """Lowest point of the cooling phase before a later, deliberate burn."""
    smooth = pd.Series(temp[: burn + 1]).rolling(5, min_periods=1).mean()
    drop_from_peak = smooth.cummax() - smooth
    return int(drop_from_peak.idxmax()) - REHEAT_MARGIN_S


def summarise_experiments(clean: pd.DataFrame) -> pd.DataFrame:
    """Add event times to the paper's metadata, one row per experiment."""
    meta = pd.read_csv(METADATA_FILE)
    info = pd.DataFrame(CELL_INFO).T.rename_axis("cell_type").reset_index()
    info["cell_type"] = info["cell_type"].astype(int)
    info["capacity_ah"] = info["capacity_ah"].astype(float)
    meta = meta.merge(info, on="cell_type", how="left")

    rows = []
    for exp_id in meta["experiment_id"]:
        temp = clean.loc[clean["experiment_id"] == exp_id, "surface_temp_c"].to_numpy()
        row = {"experiment_id": exp_id, "n_readings": len(temp), "usable": len(temp) > 0,
               "ignition_time_s": np.nan, "reheat_start_s": np.nan, "last_valid_time_s": np.nan}
        if len(temp):
            jump = find_ignition(temp)
            ignited = meta.loc[meta["experiment_id"] == exp_id, "paper_outcome"].item() != "no_ignition"
            if ignited:
                if jump is None:
                    raise ValueError(f"Exp {exp_id}: the paper reports ignition but none was found")
                row["ignition_time_s"] = jump
                row["last_valid_time_s"] = jump - 1
            elif jump is not None:
                # No ignition in the test itself; the cell was heated again afterwards.
                row["reheat_start_s"] = find_reheat_start(temp, jump)
                row["last_valid_time_s"] = row["reheat_start_s"] - 1
            else:
                row["last_valid_time_s"] = len(temp) - 1
        rows.append(row)

    out = meta.merge(pd.DataFrame(rows), on="experiment_id")
    for col in ["heater_stop_after_svb_s", "ignition_time_s", "reheat_start_s", "last_valid_time_s"]:
        out[col] = out[col].astype("Int64")
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add features to each test separately. The formulas are in features.py."""
    df = df.sort_values(["experiment_id", "time_s"]).copy()
    df["initial_temp_c"] = df.groupby("experiment_id")["surface_temp_c"].transform("first")
    df["temp_rise_c"] = df["surface_temp_c"] - df["initial_temp_c"]
    parts = []
    for _, test in df.groupby("experiment_id"):
        computed = compute_features(test["surface_temp_c"]).drop(columns="surface_temp_c")
        parts.append(computed.set_index(test.index))
    return df.join(pd.concat(parts))


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Label each reading by how soon ignition follows."""
    df = df.copy()
    to_ignition = (df["ignition_time_s"] - df["time_s"]).astype("Float64")
    observed_ahead = df["last_valid_time_s"] - df["time_s"]
    ignites = df["ignition_time_s"].notna()

    label = pd.Series(pd.NA, index=df.index, dtype="Int64")
    label[ignites] = (to_ignition[ignites] <= HORIZON_S).astype("Int64")
    # Without ignition, "0" is only known if we watched the cell for the full horizon.
    label[~ignites & (observed_ahead >= HORIZON_S)] = 0

    df["time_to_ignition_s"] = to_ignition
    df["ignition_within_180s"] = label
    df["risk_level"] = pd.Series(pd.NA, index=df.index, dtype="string")
    df.loc[label == 0, "risk_level"] = "normal"
    df.loc[label == 1, "risk_level"] = "warning"
    df.loc[(label == 1) & (to_ignition <= CRITICAL_S), "risk_level"] = "critical"
    return df


def build() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    readings = load_raw()
    experiments = summarise_experiments(readings)

    test_info = ["experiment_id", "cell_type", "cathode", "capacity_ah", "soc_percent"]
    events = ["ignition_time_s", "last_valid_time_s"]
    clean = readings.merge(experiments[test_info + events], on="experiment_id", how="left")
    clean["before_event"] = (clean["time_s"] <= clean["last_valid_time_s"]).astype(bool)

    model = clean[clean["before_event"]]
    model = add_labels(add_features(model))
    # Drop readings without a known label or without 40 s of history.
    model = model.dropna(subset=["ignition_within_180s", "dT_dt_change_30s"])
    features = ["initial_temp_c", "temp_rise_c", "dT_dt_10s", "dT_dt_30s",
                "dT_dt_change_30s", "temp_mean_30s", "temp_std_30s"]
    labels = ["time_to_ignition_s", "ignition_within_180s", "risk_level"]
    model = model[test_info + ["time_s", "surface_temp_c"] + features + labels].reset_index(drop=True)

    clean = clean[test_info + ["time_s", "surface_temp_c", "before_event"]]
    return experiments, clean, model


def main() -> None:
    experiments, clean, model = build()
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    experiments.to_csv(CLEANED_DIR / "nist_experiments.csv", index=False)
    clean.to_csv(CLEANED_DIR / "nist_timeseries_clean.csv", index=False)
    model.round(5).to_csv(PROCESSED_DIR / "nist_early_warning.csv", index=False)

    print(f"Experiments listed: {len(experiments)}, usable: {int(experiments['usable'].sum())}")
    print(f"Clean readings: {len(clean):,}")
    print(f"Model-ready readings: {len(model):,} from {model['experiment_id'].nunique()} experiments")
    print("\nReadings per risk level:")
    print(model["risk_level"].value_counts().to_string())
    print("\nUsable experiments by outcome:")
    print(experiments[experiments["usable"]].groupby(["cell_type", "paper_outcome"]).size().to_string())


if __name__ == "__main__":
    main()
