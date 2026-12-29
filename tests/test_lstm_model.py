"""Checks for the LSTM. Only the comparison with PyTorch is skipped if PyTorch is missing or blocked.
    python -m pytest tests/test_lstm_model.py
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lstm_model.predict import load_model, min_readings, predict, predict_series  # noqa: E402
from lstm_model.preprocessing import (METRICS_DIR, MODEL_DIR, READINGS_FILE, ROOT, TEST_FOLD,  # noqa: E402
                                      load_rows, load_training_rows, make_windows, windows_for)

needs_model = pytest.mark.skipif(not (MODEL_DIR / "lstm_weights.npz").exists(), reason="Run train.py first")
needs_results = pytest.mark.skipif(not (METRICS_DIR / "lstm_predictions.csv").exists(),
                                   reason="Run evaluate.py --final first")


def temps(exp_id):
    data = pd.read_csv(READINGS_FILE)
    return data.loc[(data["experiment_id"] == exp_id) & data["before_event"], "surface_temp_c"].to_numpy()


# --- Windows ----------------------------------------------------------------------

def test_windows_match_the_example():
    expected = [[20, 20, 20], [20, 20, 21], [20, 21, 22], [21, 22, 23]]
    assert make_windows([20, 21, 22, 23], 3).tolist() == expected


@pytest.mark.parametrize("window", [41, 60])
def test_each_window_ends_at_its_own_reading(window):
    rows = load_training_rows()
    np.testing.assert_allclose(windows_for(rows, window)[:, -1], rows["surface_temp_c"], atol=1e-4)


def test_scored_rows_are_the_same_as_for_xgboost():
    xgboost_rows = pd.read_csv(METRICS_DIR / "xgboost_predictions.csv")
    keys = ["experiment_id", "time_s", "fold", "ignition_within_180s", "ignition_within_60s"]
    a = load_rows()[keys].sort_values(keys[:2]).reset_index(drop=True)
    b = xgboost_rows[keys].sort_values(keys[:2]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


# --- No leakage -------------------------------------------------------------------

def test_code_is_independent_of_the_xgboost_model():
    for file in (ROOT / "lstm_model").glob("*.py"):
        text = file.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+xgboost", text, flags=re.MULTILINE), file.name


@needs_model
def test_model_never_saw_the_test_experiments():
    rows = load_rows()
    test_ids = set(rows.loc[rows["fold"] == TEST_FOLD, "experiment_id"])
    assert len(test_ids) == 15
    assert not test_ids & set(load_model()[0]["trained_on_experiments"])


@needs_model
def test_saved_model_uses_the_tuning_winner():
    settings = load_model()[0]["settings"]
    winner = pd.read_csv(METRICS_DIR / "lstm_tuning.csv").iloc[0]
    assert all(winner[name] == value for name, value in settings.items())
    assert len(load_model()[1]) == load_model()[0]["networks"]


@needs_model
def test_later_readings_do_not_change_earlier_predictions():
    original = temps(1)
    changed = original.copy()
    changed[400:] = 25.0
    pd.testing.assert_frame_equal(predict_series(original)[:400], predict_series(changed)[:400], atol=1e-6)


# --- Predictions without PyTorch ---------------------------------------------------

@needs_model
def test_predictions_do_not_load_pytorch():
    """Windows may block PyTorch. The app must keep working then."""
    code = ("import sys; from lstm_model.predict import predict; import backend.main; "
            "print(predict([25.0] * 60)['status'], 'torch' in sys.modules)")
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert run.stdout.split() == ["Safe", "False"]


@needs_model
def test_numpy_and_pytorch_give_the_same_answers():
    try:
        import torch
    except (ImportError, OSError) as error:
        pytest.skip(f"PyTorch is missing or blocked: {error}")
    from lstm_model.model import ThermalLSTM, predict_windows

    config, networks = load_model()
    s, originals = config["settings"], []
    for weights in torch.load(MODEL_DIR / "lstm_model.pt", map_location="cpu", weights_only=True):
        originals.append(ThermalLSTM(s["hidden"], s["layers"], s["dropout"]))
        originals[-1].load_state_dict(weights)
    windows = make_windows(temps(1), s["window"])
    np.testing.assert_allclose(predict_windows(networks, windows, config["scaler"]),
                               predict_windows(originals, windows, config["scaler"]), atol=1e-5)


# --- Prediction function ----------------------------------------------------------

@needs_model
def test_returns_the_fields_the_backend_expects():
    result = predict(temps(1)[:300])
    assert set(result) == {"model", "status", "risk_score", "probability_180s", "probability_60s",
                           "early_warning", "contributions", "inside_tested_range"}
    assert result["model"] == "lstm" and result["status"] in {"Safe", "Warning", "Critical"}
    assert json.loads(json.dumps(result)) == result


@needs_model
def test_sensible_answers_for_obvious_cases():
    assert predict([25.0] * 60)["status"] == "Safe"
    assert predict(temps(1))["early_warning"]


@needs_model
@pytest.mark.parametrize("bad", [
    [25.0] * 10, [], [25.0] * 50 + [float("nan")], [25.0] * 50 + ["hot"], [[25.0] * 60], [25.0] * 50 + [5000.0],
])
def test_bad_input_is_refused(bad):
    with pytest.raises(ValueError):
        predict(bad)


@needs_model
def test_shortest_allowed_input_works():
    assert predict([25.0] * min_readings())["status"] == "Safe"


@needs_model
@needs_results
def test_prediction_function_matches_the_evaluation():
    saved = pd.read_csv(METRICS_DIR / "lstm_predictions.csv").query("fold == @TEST_FOLD")
    for exp_id, group in saved.groupby("experiment_id"):
        series = predict_series(temps(exp_id)).set_index("second").loc[group["time_s"]]
        np.testing.assert_allclose(series["probability_180s"], group["probability_warning"], atol=1e-5)
        np.testing.assert_allclose(series["probability_60s"], group["probability_critical"], atol=1e-5)
