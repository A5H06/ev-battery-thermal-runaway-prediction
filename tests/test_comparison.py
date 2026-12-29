"""Checks for the model comparison. Run after evaluation/compare.py:
    python -m pytest tests/test_comparison.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch", reason="PyTorch is not installed")
from evaluation.compare import (KEYS, METRICS_DIR, OUTPUT, TARGET, count_alarms,  # noqa: E402
                                false_alarms_at_recall, load_predictions)
from evaluation.cooling_check import cooling_row  # noqa: E402
from lstm_model.predict import predict as lstm_predict  # noqa: E402
from xgboost_model.predict import predict as xgboost_predict  # noqa: E402


@pytest.fixture(scope="module")
def rows():
    return load_predictions()


@pytest.fixture(scope="module")
def table():
    return pd.read_csv(OUTPUT / "comparison_table.csv", index_col=0, header=[0, 1])


def test_both_models_are_scored_on_every_reading_once(rows):
    expected = pd.read_csv(METRICS_DIR.parents[1] / "datasets/processed/nist_features.csv", usecols=KEYS)
    assert len(rows) == len(expected) and not rows.duplicated(KEYS).any()
    assert rows.notna().drop(columns="time_to_ignition_s").all().all()


@pytest.mark.parametrize("part,saved", [("test_set", "test_set"), ("all_75_in_rotation", "rotation")])
def test_table_agrees_with_each_models_own_results(table, part, saved):
    """The comparison must show the same numbers as the two separate reports."""
    for name, file in (("XGBoost", "xgboost_results.json"), ("LSTM", "lstm_results.json")):
        own = json.loads((METRICS_DIR / file).read_text())[saved][name]
        for metric, value in own.items():
            assert table[part, name][metric] == pytest.approx(value, abs=1e-3), (name, metric)


def test_luck_label_matches_the_range():
    d = pd.read_csv(OUTPUT / "differences.csv")
    crosses_zero = (d["low"] <= 0) & (d["high"] >= 0)
    assert (d["could_be_luck"] == crosses_zero).all()
    assert ((d["low"] <= d["value"]) & (d["value"] <= d["high"])).all()


def test_both_models_run_together_and_return_the_same_fields():
    hot = [25 + 0.4 * second for second in range(330)]
    for readings in ([25.0] * 60, hot):
        a, b = xgboost_predict(readings), lstm_predict(readings)
        assert set(a) == set(b)
        assert (a["model"], b["model"]) == ("xgboost", "lstm")


def test_counting_separate_alarms():
    example = pd.DataFrame({"experiment_id": [1] * 40 + [2] * 40})
    alarm = np.zeros(80, dtype=bool)
    alarm[5:15] = alarm[20:30] = True      # experiment 1: two alarms
    alarm[33:36] = True                    # too short to count
    alarm[36:40] = False
    alarm[45:80] = True                    # experiment 2: one long alarm
    assert count_alarms(example, alarm).tolist() == [2, 1]


def test_time_until_an_alarm_clears():
    temperature = np.array([100.0] * 10 + [150] + [140] * 9 + [130] * 10)       # hottest at second 10
    alarm = np.zeros(30, dtype=bool)
    alarm[5:20] = True
    row = cooling_row(1, "test", temperature, alarm)
    assert row["alarm_clears"] and row["clears_after_peak_s"] == 10 and row["temp_when_cleared_c"] == 130
    assert row["share_of_cooling_in_alarm"] == pytest.approx(9 / 19)
    assert not cooling_row(1, "test", temperature, np.ones(30, dtype=bool))["alarm_clears"]
    assert cooling_row(1, "test", temperature, np.zeros(30, dtype=bool))["clears_after_peak_s"] == 0


def test_false_alarms_at_a_fixed_recall():
    example = pd.DataFrame({TARGET: [1, 1, 0, 0, 0, 0], "score": [.9, .4, .5, .3, .2, .1]})
    assert false_alarms_at_recall(example, "score", 1.0) == pytest.approx(0.25)     # one of four
    assert false_alarms_at_recall(example, "score", 0.5) == 0
