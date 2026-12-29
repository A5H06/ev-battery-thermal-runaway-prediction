"""Checks on the NIST dataset. Run from the project folder: python -m pytest tests"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_preparation"))
import build_features  # noqa: E402
import build_nist_dataset as nist  # noqa: E402
import features  # noqa: E402
import make_split  # noqa: E402

NIST_SHA256 = "072b1650643806900eb19dd2f058c6608b98ac47d05f45307c856881b202a89c"


@pytest.fixture(scope="module")
def tables():
    return nist.build()


def test_raw_file_is_the_one_nist_published():
    assert hashlib.sha256(nist.RAW_FILE.read_bytes()).hexdigest() == NIST_SHA256


def test_experiment_counts_match_the_paper(tables):
    experiments, _, _ = tables
    continuous = experiments["paper_outcome"] == "continuous_ignition"
    counts = experiments.groupby(["cell_type", continuous]).size()
    assert counts[(18650, True)] == 14 and counts[(18650, False)] == 29
    assert counts[(21700, True)] == 12 and counts[(21700, False)] == 22
    assert set(experiments.loc[~experiments["usable"], "experiment_id"]) == {3, 17}


@pytest.mark.parametrize("cell, soc, paper_mean_s", [
    (18650, 100, 513.5), (18650, 75, 549.7), (18650, 50, 641.3), (18650, 25, 689.5),
    (21700, 100, 615.3), (21700, 75, 690.3), (21700, 50, 782.3), (21700, 25, 936.0),
])
def test_ignition_times_agree_with_table_2(tables, cell, soc, paper_mean_s):
    experiments, _, _ = tables
    group = experiments[(experiments["cell_type"] == cell) & (experiments["soc_percent"] == soc)
                        & (experiments["paper_outcome"] == "continuous_ignition")]
    # Exp 2 and Exp 12 ignited about 80 s later than their repeats. The spread
    # printed in Table 2 is too small to include them, so they are left out here.
    group = group[~group["experiment_id"].isin([2, 12])]
    assert abs(group["ignition_time_s"].mean() - paper_mean_s) <= 10


def test_every_temperature_is_an_original_reading(tables):
    _, clean, model = tables
    raw = nist.load_raw().set_index(["experiment_id", "time_s"])["surface_temp_c"]
    for table in (clean, model):
        keys = pd.MultiIndex.from_frame(table[["experiment_id", "time_s"]])
        assert not keys.duplicated().any()
        np.testing.assert_array_equal(raw.loc[keys].to_numpy(), table["surface_temp_c"].to_numpy())


def test_no_readings_from_after_the_event(tables):
    experiments, _, model = tables
    last = model["experiment_id"].map(experiments.set_index("experiment_id")["last_valid_time_s"])
    assert (model["time_s"] <= last).all()


def test_labels_follow_the_definition(tables):
    experiments, _, model = tables
    tti = model["time_to_ignition_s"].astype(float)
    ignites = tti.notna()
    label = model["ignition_within_180s"].astype(int)
    assert ((tti[ignites] <= 180).astype(int) == label[ignites]).all()
    assert (label[~ignites] == 0).all()
    last = model["experiment_id"].map(experiments.set_index("experiment_id")["last_valid_time_s"])
    assert ((last - model["time_s"])[~ignites] >= 180).all()
    assert ((model["risk_level"] == "critical") == (tti <= 60)).all()


def test_split_is_complete_balanced_and_unchanged(tables):
    experiments, _, model = tables
    split = make_split.make_split(experiments)
    assert set(split["experiment_id"]) == set(model["experiment_id"])
    assert not split["experiment_id"].duplicated().any()
    assert (split.groupby("fold").size() == 15).all()
    assert (~split["ignited"]).groupby(split["fold"]).sum().between(3, 4).all()
    # Both models rely on the saved file, so it must not drift.
    saved = pd.read_csv(make_split.SPLIT_FILE)
    assert dict(zip(saved["experiment_id"], saved["fold"])) == dict(zip(split["experiment_id"], split["fold"]))


def test_features_on_a_simple_example():
    """Heat at 1 °C/s for 100 s, then cool at 0.5 °C/s: the answers are known."""
    temps = np.concatenate([20 + np.arange(101.0), 120 - 0.5 * np.arange(1, 61)])
    out = features.compute_features(temps)
    heating, cooling = out.iloc[90], out.iloc[160]
    assert heating["dT_dt_10s"] == heating["dT_dt_30s"] == heating["dT_dt_60s"] == 1
    assert heating["dT_dt_change_30s"] == heating["drop_from_peak_c"] == heating["seconds_since_peak"] == 0
    assert cooling["dT_dt_30s"] == -0.5
    assert cooling["drop_from_peak_c"] == 30 and cooling["seconds_since_peak"] == 60


def test_core_features_are_ready_after_41_readings():
    out = features.compute_features(np.linspace(20, 60, 100))[features.CORE_FEATURES]
    first_complete = out.notna().all(axis=1).idxmax()
    assert first_complete + 1 == features.MIN_READINGS


def test_feature_file_matches_labels_and_split(tables):
    _, _, model = tables
    data = pd.read_csv(build_features.OUTPUT_FILE)
    assert len(data) == len(model)
    assert data[features.CORE_FEATURES + features.CELL_FEATURES + features.OTHER_FEATURES].notna().all().all()
    assert (data["ignition_within_180s"].to_numpy() == model["ignition_within_180s"].astype(int).to_numpy()).all()
    assert (data.groupby("experiment_id")["fold"].nunique() == 1).all()
    assert set(data.loc[data["fold"] == make_split.TEST_FOLD, "split"]) == {"test"}


def test_features_do_not_use_the_future():
    """Cutting off the future must not change any feature value."""
    readings = nist.load_raw()
    readings = readings[readings["experiment_id"].isin([1, 45, 81])]
    full = nist.add_features(readings)
    cut = nist.add_features(readings[readings["time_s"] <= 400])
    expected = full[full["time_s"] <= 400]
    pd.testing.assert_frame_equal(cut.reset_index(drop=True), expected.reset_index(drop=True))
