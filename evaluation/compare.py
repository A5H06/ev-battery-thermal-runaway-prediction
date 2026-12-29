"""Compare XGBoost, the LSTM and a simple temperature alarm on identical readings.

Run from the project folder, after both evaluate.py scripts (about a minute):
    python evaluation/compare.py

Differences come with a 95% range, found by redrawing whole experiments at random.
If the range includes zero, the difference could be luck.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.scoring import TARGET, per_test_results, reading_metrics, sustained, test_metrics  # noqa: E402

METRICS_DIR, OUTPUT = ROOT / "evaluation/metrics", ROOT / "evaluation/comparison"
KEYS = ["experiment_id", "time_s"]
TEST_FOLD = 1
XGB, LSTM, TEMP = "XGBoost", "LSTM", "Temperature alarm"
MODELS = {XGB: "xgb", LSTM: "lstm", TEMP: "temp"}      # name -> short column name
DRAWS = 500


def load_predictions() -> pd.DataFrame:
    """One table with the predictions of both models for the same 52,296 readings."""
    xgb = pd.read_csv(METRICS_DIR / "xgboost_predictions.csv").sort_values(KEYS).reset_index(drop=True)
    lstm = pd.read_csv(METRICS_DIR / "lstm_predictions.csv").sort_values(KEYS).reset_index(drop=True)
    shared = KEYS + ["fold", TARGET, "ignition_within_60s"]
    pd.testing.assert_frame_equal(xgb[shared], lstm[shared], check_dtype=False)
    return xgb[shared + ["surface_temp_c", "time_to_ignition_s"]].assign(
        score_xgb=xgb["probability_warning"], alarm_xgb=xgb["alarm_XGBoost"], critical_xgb=xgb["alarm_critical"],
        score_lstm=lstm["probability_warning"], alarm_lstm=lstm["alarm_LSTM"], critical_lstm=lstm["alarm_critical"],
        score_temp=xgb["surface_temp_c"], alarm_temp=xgb["alarm_Temperature alarm"])


def false_alarms_at_recall(rows: pd.DataFrame, score: str, recall: float = 0.95) -> float:
    """Compares models at the same recall, so the choice of alarm level does not matter."""
    false_alarm, found, _ = roc_curve(rows[TARGET], rows[score])
    return float(false_alarm[np.argmax(found >= recall)])


def count_alarms(rows: pd.DataFrame, alarm) -> pd.Series:
    """Separate alarms in each experiment. More than one means the alarm switched off and on again."""
    on = pd.Series(sustained(rows, alarm), index=rows.index)
    started = on & ~on.groupby(rows["experiment_id"]).shift(fill_value=False)
    return started.groupby(rows["experiment_id"]).sum()


def full_table(rows: pd.DataFrame) -> pd.DataFrame:
    table = {}
    for name, short in MODELS.items():
        alarm, score = rows[f"alarm_{short}"], rows[f"score_{short}"]
        whole = test_metrics(rows, alarm)
        table[name] = {**reading_metrics(rows, alarm, score), **whole,
                       "separate_alarms_per_test": count_alarms(rows, alarm).mean(),
                       "missed_event_rate": whole["missed_events"] / whole["ignited_tests"],
                       "false_alarm_rate_at_95_recall": false_alarms_at_recall(rows, f"score_{short}")}
    return pd.DataFrame(table)


def per_experiment(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per experiment, with the result of each model side by side."""
    out = rows.groupby("experiment_id").agg(fold=("fold", "first"), highest_temp_c=("surface_temp_c", "max"))
    for short in MODELS.values():
        r = per_test_results(rows, rows[f"alarm_{short}"]).set_index("experiment_id")
        out["ignited"] = r["ignited"]
        out[f"alarm_{short}"], out[f"lead_time_{short}"] = r["alarm_raised"], r["lead_time_s"]
        out[f"cooling_share_{short}"] = r["cooling_alarm_share"]
        out[f"separate_alarms_{short}"] = count_alarms(rows, rows[f"alarm_{short}"])
    out["models_disagree"] = (rows["alarm_xgb"] != rows["alarm_lstm"]).groupby(rows["experiment_id"]).mean()
    return out.reset_index()


def redraw(rows: pd.DataFrame, tests: pd.DataFrame) -> dict:
    """Scores for DRAWS random selections of 75 experiments. Both models get the same selections."""
    rng, columns = np.random.default_rng(42), [TARGET] + [f"{k}_{s}" for k in ("score", "alarm") for s in MODELS.values()]
    groups = {e: g.to_numpy(dtype=float) for e, g in rows.groupby("experiment_id")[columns]}
    ids, tests = np.array(list(groups)), tests.set_index("experiment_id")
    draws = {name: [] for name in MODELS}
    for _ in range(DRAWS):
        chosen = rng.choice(ids, len(ids))
        sample = np.concatenate([groups[e] for e in chosen])
        y, picked = sample[:, 0] == 1, tests.loc[chosen]
        for i, (name, short) in enumerate(MODELS.items()):
            score, alarm = sample[:, 1 + i], sample[:, 1 + len(MODELS) + i] == 1
            found, precision = alarm[y].mean(), y[alarm].mean()
            draws[name].append({
                "accuracy": (alarm == y).mean(), "precision": precision, "recall": found,
                "f1": 2 * precision * found / (precision + found), "false_alarm_rate": alarm[~y].mean(),
                "roc_auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score),
                "median_lead_time_s": picked[f"lead_time_{short}"].median(),
                "share_of_cooling_time_in_alarm": picked[f"cooling_share_{short}"].mean(),
                "separate_alarms_per_test": picked[f"separate_alarms_{short}"].mean()})
    return {name: pd.DataFrame(d) for name, d in draws.items()}


def ranges(draws: pd.DataFrame, value: pd.Series) -> pd.DataFrame:
    low, high = draws.quantile(0.025), draws.quantile(0.975)
    return pd.DataFrame({"value": value[draws.columns], "low": low, "high": high})


def describe_disagreements(rows: pd.DataFrame, tests: pd.DataFrame) -> dict:
    """How often, and when, do the two models give different alarms?"""
    x, l, y = rows["alarm_xgb"], rows["alarm_lstm"], rows[TARGET] == 1
    peak = rows.loc[rows.groupby("experiment_id")["surface_temp_c"].idxmax()].set_index("experiment_id")["time_s"]
    cooling = rows["time_s"] > rows["experiment_id"].map(peak)
    differ = x != l
    lead = tests.loc[tests["ignited"], "lead_time_lstm"] - tests.loc[tests["ignited"], "lead_time_xgb"]
    lead = lead.to_numpy()
    redrawn = np.median(np.random.default_rng(42).choice(lead, (5000, len(lead))), axis=1)
    return {
        "same_alarm": float((~differ).mean()),
        "only_xgboost_alarms": float((x & ~l).mean()), "only_lstm_alarms": float((l & ~x).mean()),
        "xgboost_right_when_they_differ": float((x == y)[differ].mean()),
        "share_of_differences_while_cooling": float(cooling[differ].mean()),
        "share_of_all_readings_while_cooling": float(cooling.mean()),
        "middle_90_percent_temperature_when_they_differ": rows.loc[differ, "surface_temp_c"].quantile([.05, .95]).tolist(),
        "ignitions_warned_earlier_by_lstm": int((lead > 0).sum()),
        "ignitions_warned_earlier_by_xgboost": int((lead < 0).sum()),
        "ignitions_warned_at_the_same_second": int((lead == 0).sum()),
        "ignitions_warned_within_15_s_of_each_other": int((np.abs(lead) <= 15).sum()),
        "lstm_extra_warning_s_median": float(np.median(lead)),
        "lstm_extra_warning_s_median_range": np.percentile(redrawn, [2.5, 97.5]).tolist(),
    }


def critical_level(rows: pd.DataFrame) -> pd.DataFrame:
    """The second alarm level: ignition within 60 s."""
    y, out = rows["ignition_within_60s"] == 1, {}
    for name in (XGB, LSTM):
        alarm = rows[f"critical_{MODELS[name]}"]
        whole = test_metrics(rows, alarm)
        out[name] = {"recall": alarm[y].mean(), "precision": y[alarm].mean(), "false_alarm_rate": alarm[~y].mean(),
                     **{k: whole[k] for k in ("ignited_tests", "missed_events", "median_lead_time_s",
                                              "tests_with_60s_warning", "safe_tests_with_alarm")}}
    return pd.DataFrame(out)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = load_predictions()
    test, tests = rows[rows["fold"] == TEST_FOLD].reset_index(drop=True), per_experiment(rows)
    tables = {"test_set": full_table(test), "all_75_in_rotation": full_table(rows)}
    pd.concat(tables, axis=1).round(4).to_csv(OUTPUT / "comparison_table.csv")
    tests.round(4).to_csv(OUTPUT / "per_experiment.csv", index=False)

    everything, draws = tables["all_75_in_rotation"], redraw(rows, tests)
    with_ranges = {n: ranges(draws[n], everything[n]) for n in MODELS}
    pairs = {f"{a} minus {b}": ranges(draws[a] - draws[b], everything[a] - everything[b])
             for a, b in ((LSTM, XGB), (XGB, TEMP), (LSTM, TEMP))}
    for d in pairs.values():
        d["could_be_luck"] = (d["low"] <= 0) & (d["high"] >= 0)
    pd.concat(with_ranges, names=["model", "metric"]).round(4).to_csv(OUTPUT / "ranges.csv")
    pd.concat(pairs, names=["comparison", "metric"]).round(4).to_csv(OUTPUT / "differences.csv")

    disagreements, critical = describe_disagreements(rows, tests), critical_level(rows)
    critical.round(4).to_csv(OUTPUT / "critical_level.csv")
    (OUTPUT / "disagreements.json").write_text(json.dumps(disagreements, indent=2))

    for name, table in tables.items():
        print(f"\n=== {name} ===\n{table.round(3).to_string()}")
    for name, d in pairs.items():
        print(f"\n=== {name}, all 75 ===\n{d.round(3).to_string()}")
    print(f"\n=== critical level (60 s), all 75 ===\n{critical.round(3).to_string()}")
    print("\n=== disagreements ===\n" + "\n".join(f"{k}: {v}" for k, v in disagreements.items()))


if __name__ == "__main__":
    main()
