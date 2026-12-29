"""How long does the alarm stay on after a saved cell starts to cool?

    python evaluation/cooling_check.py        (about two minutes)

The other scores leave out the last 180 s of each saved cell's recording, because nobody
knows what would have happened next. That also cuts off most of the cooling. This check
uses the full recordings, so it shows when each alarm really clears.

Nothing is tuned here. Each cell is predicted by models that never saw it, with the
settings and alarm levels that were already fixed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # the project folder
from evaluation.compare import LSTM, METRICS_DIR, OUTPUT, TEMP, XGB  # noqa: E402
from evaluation.scoring import HOLD_S  # noqa: E402
from lstm_model.predict import load_model  # noqa: E402
from lstm_model.preprocessing import (READINGS_FILE, TARGETS, TEST_FOLD, load_rows, make_windows,  # noqa: E402
                                      windows_for)
from xgboost_model.preprocessing import MODEL_DIR, WARNING_TARGET, compute_features, load_data  # noqa: E402
from xgboost_model.train import make_model  # noqa: E402

HOT_C = 170


def cooling_row(experiment, name, temperature, alarm) -> dict:
    """What one alarm did after the hottest moment of one recording."""
    on = pd.Series(alarm, dtype=float).rolling(HOLD_S).min().eq(1).to_numpy()
    peak = int(np.argmax(temperature))
    after = np.flatnonzero(on[peak + 1:])
    last = peak + 1 + after[-1] if len(after) else None
    clears = last is None or last < len(on) - 1
    return {"experiment_id": experiment, "model": name, "highest_temp_c": temperature[peak],
            "cooling_s": len(on) - peak - 1, "share_of_cooling_in_alarm": on[peak + 1:].mean(),
            "alarm_clears": clears,
            "clears_after_peak_s": np.nan if not clears else 0 if last is None else last - peak + 1,
            "temp_when_cleared_c": temperature[last + 1] if clears and last is not None else np.nan}


def main() -> None:
    from lstm_model.model import predict_windows     # these two need PyTorch, cooling_row() does not
    from lstm_model.train import fit_group

    readings = pd.read_csv(READINGS_FILE)
    readings = readings[readings["before_event"]]
    lstm_config, saved_networks = load_model()
    xgb_config = json.loads((MODEL_DIR / "model_config.json").read_text())
    levels = {n: json.loads((METRICS_DIR / f"{n}_results.json").read_text())["alarm_levels"] for n in ("xgboost", "lstm")}
    known = {n: pd.read_csv(METRICS_DIR / f"{n}_predictions.csv").set_index(["experiment_id", "time_s"])["probability_warning"]
             for n in ("xgboost", "lstm")}
    rows, data = load_rows(), load_data()
    windows = windows_for(rows, lstm_config["settings"]["window"])

    results = []
    for fold in sorted(rows["fold"].unique()):
        train = (rows["fold"] != fold).to_numpy()
        networks, scaler = ((saved_networks, lstm_config["scaler"]) if fold == TEST_FOLD else
                            fit_group(windows[train], rows.loc[train, TARGETS].to_numpy(),
                                      lstm_config["settings"], lstm_config["epochs"]))
        fit, features = data[data["fold"] != fold], xgb_config["features"]
        trees = make_model(xgb_config["settings"], features, xgb_config["warning"]["n_trees"])
        trees.fit(fit[features], fit[WARNING_TARGET])

        in_fold = rows[rows["fold"] == fold]
        saved = in_fold.loc[in_fold["time_to_ignition_s"].isna(), "experiment_id"].unique()
        for experiment in saved:
            g = readings[readings["experiment_id"] == experiment]
            temperature = g["surface_temp_c"].to_numpy()
            table = compute_features(temperature)[features]
            ready = table.notna().all(axis=1).to_numpy()
            score = {XGB: np.zeros(len(g)), TEMP: temperature,
                     LSTM: predict_windows(networks, make_windows(temperature, windows.shape[1]), scaler)[:, 0]}
            score[XGB][ready] = trees.predict_proba(table[ready])[:, 1]
            for name, short in ((XGB, "xgboost"), (LSTM, "lstm")):
                # The rebuilt models must repeat the predictions that were already scored.
                old = known[short].loc[experiment]
                new = pd.Series(score[name], index=g["time_s"]).loc[old.index]
                assert np.abs(new - old).max() < 1e-3, (experiment, name)
            level = levels["xgboost"][f"fold {fold}"]
            limit = {XGB: level["warning"], TEMP: level["temperature"], LSTM: levels["lstm"][f"fold {fold}"]["warning"]}
            results += [cooling_row(experiment, n, temperature, ready & (s >= limit[n])) for n, s in score.items()]
        print(f"Fold {fold} done")

    table = pd.DataFrame(results)
    table.round(4).to_csv(OUTPUT / "cooling_check.csv", index=False)
    table["group"] = np.where(table["highest_temp_c"] >= HOT_C, f"{HOT_C} C or hotter", f"below {HOT_C} C")
    for group in ("group", None):
        keys = ["model", group] if group else ["model"]
        print(table.groupby(keys).agg(cells=("experiment_id", "size"), alarm_clears=("alarm_clears", "sum"),
                                      average_share=("share_of_cooling_in_alarm", "mean"),
                                      median_clear_s=("clears_after_peak_s", "median"),
                                      longest_clear_s=("clears_after_peak_s", "max")).round(2).to_string(), "\n")


if __name__ == "__main__":
    main()
