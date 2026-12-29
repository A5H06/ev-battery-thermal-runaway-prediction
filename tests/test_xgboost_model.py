"""Checks for the XGBoost model. Run after train.py and evaluate.py:
    python -m pytest tests
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.scoring import choose_threshold, reading_metrics, test_metrics as whole_test_metrics  # noqa: E402
from xgboost_model.predict import load_models, min_readings, predict, predict_series  # noqa: E402
from xgboost_model.preprocessing import (METRICS_DIR, ROOT, TEST_FOLD, WARNING_TARGET,  # noqa: E402
                                         load_data, load_training_data)
from xgboost_model.train import make_model  # noqa: E402


@pytest.fixture(scope="module")
def readings():
    data = pd.read_csv(ROOT / "datasets/cleaned/nist_timeseries_clean.csv")
    return data[data["before_event"]]


@pytest.fixture(scope="module")
def predictions():
    return pd.read_csv(METRICS_DIR / "xgboost_predictions.csv")


def temps(readings, exp_id):
    return readings.loc[readings["experiment_id"] == exp_id, "surface_temp_c"].to_numpy()


# --- No leakage -------------------------------------------------------------------

def test_model_never_saw_the_test_experiments():
    config = load_models()[0]
    data = load_data()
    test_ids = set(data.loc[data["fold"] == TEST_FOLD, "experiment_id"])
    assert len(test_ids) == 15
    assert not test_ids & set(config["trained_on_experiments"])
    assert not test_ids & set(load_training_data()["experiment_id"])


def test_banned_columns_are_not_features():
    banned = {"time_s", "time_to_ignition_s", "experiment_id", "fold", "split", "risk_level"}
    assert not banned & set(load_models()[0]["features"])


def test_later_readings_do_not_change_earlier_predictions(readings):
    original = temps(readings, 10)
    changed = original.copy()
    changed[400:] = 25.0
    columns = ["probability_180s", "probability_60s", "status"]
    pd.testing.assert_frame_equal(predict_series(original)[columns][:400], predict_series(changed)[columns][:400])


# --- Saved model ------------------------------------------------------------------

def test_saved_model_can_be_reproduced():
    config, saved, _ = load_models()
    data, features = load_training_data(), config["features"]
    again = make_model(config["settings"], features, config["warning"]["n_trees"])
    again.fit(data[features], data[WARNING_TARGET])
    np.testing.assert_allclose(again.predict_proba(data[features]), saved.predict_proba(data[features]), atol=1e-6)


def test_prediction_function_matches_the_evaluation(readings, predictions):
    """The function the backend uses must give the same numbers as the reported results."""
    test_rows = predictions[predictions["fold"] == TEST_FOLD]
    for exp_id, group in test_rows.groupby("experiment_id"):
        series = predict_series(temps(readings, exp_id)).set_index("second")
        same_seconds = series.loc[group["time_s"]]
        np.testing.assert_allclose(same_seconds["probability_180s"], group["probability_warning"], atol=2e-5)
        np.testing.assert_allclose(same_seconds["probability_60s"], group["probability_critical"], atol=2e-5)


def test_reported_results_match_the_saved_predictions(predictions):
    results = json.loads((METRICS_DIR / "xgboost_results.json").read_text())["test_set"]["XGBoost"]
    rows = predictions[predictions["fold"] == TEST_FOLD]
    y, alarm = rows[WARNING_TARGET] == 1, rows["alarm_XGBoost"]
    assert results["recall"] == pytest.approx((alarm & y).sum() / y.sum())
    assert results["precision"] == pytest.approx((alarm & y).sum() / alarm.sum())
    assert results["false_alarm_rate"] == pytest.approx((alarm & ~y).sum() / (~y).sum())


# --- Prediction function ----------------------------------------------------------

def test_cell_at_room_temperature_is_safe():
    result = predict([25.0] * 60)
    assert result["status"] == "Safe" and not result["early_warning"] and result["risk_score"] < 1


def test_cell_about_to_ignite_is_critical(readings):
    result = predict(temps(readings, 10))
    assert result["status"] == "Critical" and result["early_warning"]


def test_result_can_be_sent_as_json(readings):
    result = predict(temps(readings, 45)[:300])
    assert json.loads(json.dumps(result)) == result
    assert 0 <= result["risk_score"] <= 100


def test_contributions_add_up_to_the_prediction(readings):
    config, model, _ = load_models()
    row = predict_series(temps(readings, 10)).iloc[[500]][config["features"]].astype(float)
    from xgboost import DMatrix
    parts = model.get_booster().predict(DMatrix(row), pred_contribs=True)[0]
    assert 1 / (1 + np.exp(-parts.sum())) == pytest.approx(model.predict_proba(row)[0, 1], abs=1e-5)


def test_warns_when_input_is_outside_the_tested_range(readings):
    assert predict(temps(readings, 10)[:300])["inside_tested_range"]
    assert not predict([-20.0] * 60)["inside_tested_range"]


@pytest.mark.parametrize("bad", [
    [25.0] * 10, [], [25.0] * 50 + [float("nan")], [25.0] * 50 + ["hot"], [[25.0] * 60], [25.0] * 50 + [5000.0],
])
def test_bad_input_is_refused(bad):
    with pytest.raises(ValueError):
        predict(bad)


def test_shortest_allowed_input_works():
    assert predict([25.0] * min_readings())["status"] == "Safe"
    with pytest.raises(ValueError):
        predict([25.0] * (min_readings() - 1))


# --- Shared scoring, checked against a small example worked out by hand -----------

def test_scoring_on_a_hand_made_example():
    ignites = pd.DataFrame({"experiment_id": 1, "time_s": range(300), "surface_temp_c": np.linspace(100, 200, 300),
                            "time_to_ignition_s": range(300, 0, -1)})
    saved = pd.DataFrame({"experiment_id": 2, "time_s": range(200), "time_to_ignition_s": np.nan,
                          "surface_temp_c": np.r_[np.linspace(100, 160, 100), np.linspace(159, 100, 100)]})
    rows = pd.concat([ignites, saved], ignore_index=True)
    rows[WARNING_TARGET] = (rows["time_to_ignition_s"] <= 180).astype(int)

    alarm = np.zeros(500, dtype=bool)
    alarm[200:300] = True      # on for the last 100 s before ignition
    alarm[50:53] = True        # a 3 s blip, too short to count as an alarm
    alarm[380:420] = True      # saved cell: on for 20 s before its peak and 20 s after

    readings_result = reading_metrics(rows, alarm)
    assert readings_result["recall"] == pytest.approx(100 / 180)
    assert readings_result["false_alarm_rate"] == pytest.approx(43 / 320)

    tests_result = whole_test_metrics(rows, alarm)
    assert tests_result["missed_events"] == 0
    assert tests_result["median_lead_time_s"] == 96      # starts at 100 s, confirmed after 5 readings
    assert tests_result["safe_tests_with_alarm"] == 1
    assert tests_result["safe_tests_alarm_clears"] == 1
    assert tests_result["share_of_cooling_time_in_alarm"] == pytest.approx(0.20, abs=0.01)


def test_threshold_prefers_recall():
    target = np.array([0] * 8 + [1] * 2)
    score = np.array([.1, .1, .1, .1, .1, .1, .1, .5, .4, .9])
    assert choose_threshold(target, score) == pytest.approx(0.4)     # catches both, accepts one false alarm
