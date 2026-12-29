"""Scoring used for every model, so XGBoost, the LSTM and simple alarms compare fairly.

Each function takes a table with one row per reading and these columns:
    experiment_id, time_s, surface_temp_c, time_to_ignition_s (blank if no ignition),
    ignition_within_180s (0 or 1)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

TARGET = "ignition_within_180s"
HOLD_S = 5               # an alarm counts only after 5 seconds in a row


def choose_threshold(target, score) -> float:
    """Alarm level with the best F2 score, which counts recall more than precision."""
    precision, recall, thresholds = precision_recall_curve(target, score)
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    return float(thresholds[np.argmax(f2[:-1])])


def sustained(rows: pd.DataFrame, alarm: np.ndarray) -> np.ndarray:
    """True where the alarm has been on for HOLD_S readings in a row."""
    on = pd.Series(np.asarray(alarm, dtype=float), index=rows.index)
    held = on.groupby(rows["experiment_id"]).transform(lambda s: s.rolling(HOLD_S).min())
    return held.fillna(0).to_numpy() == 1


def reading_metrics(rows: pd.DataFrame, alarm, score=None) -> dict:
    """Scores over individual readings. AUC values need a score, not only an alarm."""
    y = rows[TARGET].to_numpy()
    alarm = np.asarray(alarm).astype(int)
    out = {
        "accuracy": accuracy_score(y, alarm),
        "precision": precision_score(y, alarm, zero_division=0),
        "recall": recall_score(y, alarm),
        "f1": f1_score(y, alarm),
        "false_alarm_rate": float(alarm[y == 0].mean()),
        "missed_reading_rate": float(1 - alarm[y == 1].mean()),
    }
    if score is not None:
        score = np.asarray(score, dtype=float)
        hot = rows["surface_temp_c"].to_numpy() >= 140
        out["roc_auc"] = roc_auc_score(y, score)
        out["pr_auc"] = average_precision_score(y, score)
        out["roc_auc_140c_or_above"] = roc_auc_score(y[hot], score[hot])
        if score.min() >= 0 and score.max() <= 1:
            out["brier_score"] = brier_score_loss(y, score)
    return {k: float(v) for k, v in out.items()}


def per_test_results(rows: pd.DataFrame, alarm) -> pd.DataFrame:
    """One row per experiment: was there an alarm, and how early or how long?"""
    data = rows.assign(alarm=sustained(rows, alarm))
    results = []
    for exp_id, g in data.groupby("experiment_id"):
        ignited = g["time_to_ignition_s"].notna().all()
        on = g[g["alarm"]]
        row = {"experiment_id": exp_id, "ignited": bool(ignited), "alarm_raised": len(on) > 0,
               "lead_time_s": np.nan, "cooling_alarm_share": np.nan, "alarm_clears": pd.NA}
        if ignited and len(on):
            row["lead_time_s"] = on["time_to_ignition_s"].iloc[0]
        if not ignited:
            # After the hottest point the cell is cooling, so an alarm should clear.
            peak_time = g.loc[g["surface_temp_c"].idxmax(), "time_s"]
            cooling = g[g["time_s"] > peak_time]
            row["cooling_alarm_share"] = cooling["alarm"].mean()
            row["alarm_clears"] = not bool(g["alarm"].iloc[-1])
        results.append(row)
    return pd.DataFrame(results)


def test_metrics(rows: pd.DataFrame, alarm) -> dict:
    """Scores over whole experiments, which is what matters in practice."""
    r = per_test_results(rows, alarm)
    ignited, safe = r[r["ignited"]], r[~r["ignited"]]
    lead = ignited["lead_time_s"]
    return {
        "ignited_tests": len(ignited),
        "missed_events": int((~ignited["alarm_raised"]).sum()),
        "median_lead_time_s": float(lead.median()),
        "shortest_lead_time_s": float(lead.min()),
        "tests_with_60s_warning": int((lead >= 60).sum()),
        "alarm_over_180s_early": int((lead > 180).sum()),
        "safe_tests": len(safe),
        "safe_tests_with_alarm": int(safe["alarm_raised"].sum()),
        "share_of_cooling_time_in_alarm": float(safe["cooling_alarm_share"].mean()),
        "safe_tests_alarm_clears": int(safe["alarm_clears"].sum()),
    }


test_metrics.__test__ = False    # tell pytest this is not a test
