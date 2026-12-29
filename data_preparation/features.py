"""Feature formulas for the XGBoost model. The only place they are defined.

Training and the backend both call compute_features(), so they cannot disagree.
Each value uses the current reading and earlier ones only.
"""
import numpy as np
import pandas as pd

MIN_READINGS = 41        # readings needed before every core feature has a value

# Chosen in Phase 4 using the training folds (see notebooks/feature_engineering.ipynb).
CORE_FEATURES = ["surface_temp_c", "dT_dt_10s", "dT_dt_30s", "dT_dt_change_30s"]

# Known facts about the cell. Small gain, but every highly charged 21700 cell in
# the data ignited, so the model could memorise that. Compare with and without.
CELL_FEATURES = ["soc_percent", "capacity_ah"]

# Tested, but gave no clear improvement. Kept in the dataset for comparison.
OTHER_FEATURES = [
    "dT_dt_60s", "temp_mean_30s", "temp_std_30s", "drop_from_peak_c", "seconds_since_peak",
    "climbing_time_s", "max_rate_60s", "min_rate_60s", "roughness_30s", "time_above_130c_s",
]


def compute_features(temperatures) -> pd.DataFrame:
    """Features for one battery.

    temperatures: surface temperatures (°C) in time order, exactly one per second.
    Returns one row per reading. Early rows are blank where history is too short.
    """
    temp = pd.Series(np.asarray(temperatures, dtype=float))
    second = np.arange(len(temp))
    out = pd.DataFrame({"surface_temp_c": temp})

    # How fast is it heating? 10 s reacts quickly, 30 s is steadier.
    out["dT_dt_10s"] = temp.diff(10) / 10
    out["dT_dt_30s"] = temp.diff(30) / 30
    # Is the heating speeding up (positive) or slowing down (negative)?
    out["dT_dt_change_30s"] = out["dT_dt_10s"].diff(30)

    # Longer view: average rate over up to 60 s.
    start = np.maximum(second - 60, 0)
    out["dT_dt_60s"] = (temp - temp.to_numpy()[start]) / np.maximum(second - start, 1)
    # Smoothed temperature and its spread.
    out["temp_mean_30s"] = temp.rolling(30).mean()
    out["temp_std_30s"] = temp.rolling(30).std()

    # Has the cell started to cool, and for how long?
    peak = temp.cummax()
    out["drop_from_peak_c"] = peak - temp
    peak_second = pd.Series(np.where(temp >= peak, second, np.nan)).ffill()
    out["seconds_since_peak"] = second - peak_second
    # For how many seconds in a row has the heating rate been rising?
    rising = out["dT_dt_10s"].rolling(10, min_periods=1).mean().diff(10) > 0
    out["climbing_time_s"] = rising.groupby((~rising).cumsum()).cumsum().astype(int)

    # Fastest and slowest heating in the last minute.
    out["max_rate_60s"] = out["dT_dt_10s"].rolling(60, min_periods=1).max()
    out["min_rate_60s"] = out["dT_dt_10s"].rolling(60, min_periods=1).min()
    # How uneven are the second-to-second changes?
    out["roughness_30s"] = temp.diff().rolling(30).std()
    # Total time spent at a temperature where internal reactions are under way.
    out["time_above_130c_s"] = (temp >= 130).cumsum()
    # Same rounding as the saved training file, so live predictions match exactly.
    return out.round(5)
