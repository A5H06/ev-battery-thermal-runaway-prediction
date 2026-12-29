"""Checks for the data from the two other laboratories.
    python -m pytest tests/test_external_data.py
"""
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("torch", reason="PyTorch is not installed")
from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402

RAW, DATA = ROOT / "datasets/raw", ROOT / "datasets/external"
INDEX = pd.read_csv(DATA / "index.csv").set_index("file")
RESULTS = pd.read_csv(ROOT / "evaluation/comparison/external_test.csv").set_index(["file", "model"])


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as running:
        yield running


def test_every_usable_sheffield_test_is_there_and_unchanged():
    originals = {p.stem for p in (RAW / "sheffield").glob("*.csv")}
    copies = {name[len("sheffield_"):-4] for name in INDEX.index if name.startswith("sheffield")}
    assert len(originals) == 27 and originals - copies == {"250129-003"}          # its sensor failed
    for name in copies:
        original = pd.read_csv(RAW / f"sheffield/{name}.csv")["Cell Temperature (degC)"]
        copy = pd.read_csv(DATA / f"sheffield_{name}.csv")
        end = len(copy)
        assert copy["temperature_c"].tolist() == original[:end].tolist()
        assert original[end] - original[end - 1] >= 10                            # it stops right before the jump
        assert original[end:end + 60].max() > original[end - 1] + 80              # and the jump was a real runaway


@pytest.mark.parametrize("file,archive,sensor", [
    ("driving_cell_uniform_heating.csv", "Uniform", "T_1_C"),
    ("driving_cell_uniform_heating_hottest_sensor.csv", "Uniform", "T_3_C"),
    ("driving_cell_local_heating.csv", "Local", "T_1_C"),
])
def test_driving_cell_values_are_unchanged(file, archive, sensor):
    with zipfile.ZipFile(RAW / f"clausthal/{archive}ThermalFault.zip") as z:
        original = pd.read_csv(io.BytesIO(z.read(f"{archive}ThermalFault/ThermalFault{archive}.csv")), sep=";")
    original = original.dropna(subset=["t_s", "T_1_C"]).set_index("t_s")
    copy = pd.read_csv(DATA / file)
    same_seconds = original.loc[copy["time_s"] + 2]                               # our second 0 is their second 2
    for ours, theirs in (("temperature_c", sensor), ("voltage_v", "U_meas_V"), ("current_a", "I_meas_A")):
        assert copy[ours].astype(object).where(copy[ours].notna(), None).tolist() == \
            same_seconds[theirs].astype(object).where(same_seconds[theirs].notna(), None).tolist()


@pytest.mark.parametrize("file", INDEX.index)
def test_the_app_accepts_each_file_and_gives_the_saved_result(client, file):
    check = client.post("/data/check-csv", files={"file": (file, (DATA / file).read_bytes())}).json()
    assert check["valid"] and check["row_count"] == INDEX.loc[file, "rows"], check["problems"]
    request = {"readings": check["readings"], "source": "csv", "save_to_history": False}
    models = client.post("/predict/compare", json=request).json()["models"]
    for name, answer in models.items():
        saved = RESULTS.loc[(file, name)]
        for column, levels in (("first_warning_s", {"Warning", "Critical"}), ("first_critical_s", {"Critical"})):
            shown = next((c["second"] for c in answer["alert_changes"] if c["level"] in levels), None)
            assert shown == (None if pd.isna(saved[column]) else saved[column]), (name, column)
