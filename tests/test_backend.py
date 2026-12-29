"""Checks for the backend. They use a temporary database, never your real history.
    python -m pytest tests/test_backend.py
"""
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch", reason="PyTorch is not installed")
from fastapi.testclient import TestClient  # noqa: E402

from backend import config  # noqa: E402
from backend.main import app  # noqa: E402
from backend.services import models as model_service  # noqa: E402
from backend.services.alerts import alert_changes, hold_alerts  # noqa: E402
from backend.services.readings import read_csv  # noqa: E402
from data_preparation import make_demo_files  # noqa: E402
from lstm_model import predict as lstm  # noqa: E402
from xgboost_model import predict as xgboost  # noqa: E402

ENDPOINTS = ["/predict/xgboost", "/predict/lstm", "/predict/compare"]
HEATING = [25 + 0.4 * s for s in range(60)]


def body(temperatures, **extra) -> dict:
    return {"readings": [{"temperature_c": float(t)} for t in temperatures], **extra}


@pytest.fixture(scope="module")
def server():
    with TestClient(app) as client:      # loads both models once
        yield client


@pytest.fixture
def client(server, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_FILE", tmp_path / "history.db")
    return server


@pytest.fixture
def break_model(monkeypatch):
    def run(name, problem="The saved model file is missing. Run its train.py."):
        monkeypatch.setattr(model_service.MODELS[name], "module", None)
        monkeypatch.setattr(model_service.MODELS[name], "problem", problem)
    return run


# --- Predictions ------------------------------------------------------------------

@pytest.mark.parametrize("sample", ["exp10", "exp45", "exp67"])
def test_answers_match_each_model_used_on_its_own(client, sample):
    """The backend must not change what the models say."""
    readings = client.get(f"/samples/{sample}").json()["readings"]
    temperatures = [r["temperature_c"] for r in readings]
    answer = client.post("/predict/compare", json={"readings": readings}).json()
    for name, module in (("xgboost", xgboost), ("lstm", lstm)):
        own = module.predict(temperatures)
        shown = answer["models"][name]
        for field in ("status", "risk_score", "probability_180s", "probability_60s", "early_warning",
                      "contributions", "inside_tested_range"):
            assert shown[field] == own[field], (name, field)
        assert answer["series"]["models"][name]["risk_score"][-1] == own["risk_score"]
    assert answer["overall"]["from_model"] == "xgboost"
    assert answer["overall"]["risk_score"] == answer["models"]["xgboost"]["risk_score"]


@pytest.mark.parametrize("path,names", list(zip(ENDPOINTS, (["xgboost"], ["lstm"], ["xgboost", "lstm"]))))
def test_each_endpoint_uses_the_right_models(client, path, names):
    response = client.post(path, json=body(HEATING))
    assert response.status_code == 200
    answer = response.json()
    assert list(answer["models"]) == names
    assert (answer["agreement"] is not None) == (len(names) == 2)
    lengths = {len(v) for k, v in answer["series"].items() if k != "models"}
    lengths |= {len(v) for m in answer["series"]["models"].values() for v in m.values()}
    assert lengths == {60}


def test_ignited_sample_ends_critical_and_cool_cell_is_safe(client):
    hot = client.get("/samples/exp10").json()["readings"]
    assert client.post("/predict/compare", json={"readings": hot}).json()["overall"]["alert"] == "Critical"
    cool = client.post("/predict/compare", json=body([25.0] * 60)).json()
    assert {m["alert"] for m in cool["models"].values()} == {"Safe"}


def test_voltage_and_current_are_shown_but_never_change_the_prediction(client):
    plain = body(HEATING)
    extra = body(HEATING)
    for r in extra["readings"]:
        r |= {"voltage_v": 3.7, "current_a": -50, "internal_resistance_mohm": 2}
    a, b = (client.post("/predict/compare", json=x).json() for x in (plain, extra))
    assert a["models"] == b["models"]
    assert a["latest"]["voltage_v"] is None and b["latest"]["voltage_v"] == 3.7
    assert any("The voltage, current and internal resistance values" in n for n in b["notes"])
    assert any("temperature only" in n for n in b["notes"]) and not any("temperature only" in n for n in a["notes"])


def test_warns_when_readings_are_outside_the_tested_range(client):
    notes = client.post("/predict/compare", json=body([900.0] * 60)).json()["notes"]
    assert any("outside the range" in n for n in notes)


# --- Bad input --------------------------------------------------------------------

@pytest.mark.parametrize("change,expected", [
    (lambda b: b.pop("readings"), "readings"),
    (lambda b: b.update(readings=b["readings"][:44]), "at least 45"),
    (lambda b: b.update(readings=b["readings"][:1] * 10_001), "at most 10000"),
    (lambda b: b["readings"][3].update(temperature_c="hot"), "readings.3.temperature_c"),
    (lambda b: b["readings"][3].update(temperature_c=None), "readings.3.temperature_c"),
    (lambda b: b["readings"][3].update(temperature_c=float("nan")), "finite"),
    (lambda b: b["readings"][3].update(temperature_c=5000), "1500"),
    (lambda b: b["readings"][3].update(temprature=1), "temprature"),
    (lambda b: b["readings"][3].update(time_s=3), "every reading, or for none"),
    (lambda b: [r.update(time_s=2 * i) for i, r in enumerate(b["readings"])], "1 second apart"),
    (lambda b: [r.update(time_s=60 - i) for i, r in enumerate(b["readings"])], "1 second apart"),
    (lambda b: b.update(source="live"), "source"),
])
def test_bad_requests_are_refused_with_a_reason(client, change, expected):
    data = body(HEATING)
    change(data)
    response = client.post("/predict/compare", content=json.dumps(data), headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str) and expected in response.json()["detail"]
    assert client.get("/history").json()["total"] == 0


# --- A model is missing -----------------------------------------------------------

@pytest.mark.parametrize("broken,working", [("xgboost", "lstm"), ("lstm", "xgboost")])
def test_one_missing_model_does_not_stop_the_other(client, break_model, broken, working):
    break_model(broken)
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["status"] == "degraded"
    assert not health.json()["models"][broken]["available"] and health.json()["models"][working]["available"]

    answer = client.post("/predict/compare", json=body(HEATING)).json()
    assert answer["overall"]["from_model"] == working and answer["agreement"] is None
    assert answer["models"][broken]["risk_score"] is None and "missing" in answer["models"][broken]["problem"]
    assert any("is unavailable" in n for n in answer["notes"])

    refused = client.post(f"/predict/{broken}", json=body(HEATING))
    assert refused.status_code == 503 and "missing" in refused.json()["detail"]
    assert client.post(f"/predict/{working}", json=body(HEATING)).status_code == 200
    assert client.get("/model-info").json()["models"][broken]["available"] is False


def test_both_models_missing(client, break_model):
    break_model("xgboost")
    break_model("lstm")
    assert client.get("/health").json()["status"] == "unavailable"
    assert client.post("/predict/compare", json=body(HEATING)).status_code == 503
    assert client.get("/history").status_code == 200


@pytest.mark.parametrize("stage,error,expected", [
    ("import", ImportError("blocked", name="torch"), "missing or blocked: torch"),
    ("import", RuntimeError("C:/secret/xgboost.dll was blocked"), "could not start (RuntimeError)"),
    ("predict", ImportError("needs scikit-learn"), "missing or blocked"),
    ("predict", FileNotFoundError("C:/secret/path"), "model file is missing"),
    ("predict", ValueError("damaged"), "could not be loaded (ValueError)"),
])
def test_loading_problems_are_reported_and_do_not_crash(monkeypatch, stage, error, expected):
    def fail(_):
        raise error
    broken = SimpleNamespace(min_readings=lambda: 41, predict=fail)
    monkeypatch.setattr(model_service, "import_module", fail if stage == "import" else lambda _: broken)
    model = model_service.Model("Test", "nothing")
    model.load()
    assert not model.available and expected in model.problem and "secret" not in model.problem


# --- History ----------------------------------------------------------------------

def test_history_keeps_every_prediction_newest_first(client):
    hot = client.get("/samples/exp10").json()["readings"]
    client.post("/predict/xgboost", json=body([25.0] * 60, battery_id="first"))
    client.post("/predict/compare", json={"battery_id": "second", "source": "sample", "readings": hot})
    history = client.get("/history").json()
    assert history["total"] == 2 and [i["battery_id"] for i in history["items"]] == ["second", "first"]
    assert history["items"][1]["lstm_risk_score"] is None and history["items"][0]["lstm_risk_score"] > 50

    def found(query):
        return [i["battery_id"] for i in client.get(f"/history?{query}").json()["items"]]
    assert found("alerts_only=true") == found("alert=Critical") == found("source=sample") == ["second"]
    assert found("alert=Safe") == found("limit=1&offset=1") == ["first"]
    assert client.get("/history?limit=0").status_code == client.get("/history?alert=Danger").status_code == 422


def test_looking_back_is_not_saved_and_matches_the_full_recording(client):
    """The dashboard asks what the models said at an earlier second."""
    readings = client.get("/samples/exp67").json()["readings"]
    full = client.post("/predict/compare", json={"readings": readings, "save_to_history": False}).json()
    for second in (44, 500, 790, 860):
        then = client.post("/predict/compare", json={"readings": readings[:second + 1], "save_to_history": False}).json()
        assert then["history_id"] is None and not any("saved" in n for n in then["notes"])
        for name, series in full["series"]["models"].items():
            for field in ("risk_score", "probability_60s", "status", "alert"):
                assert then["models"][name][field] == series[field][second], (name, field, second)
    assert client.get("/history").json()["total"] == 0


def test_the_simulated_sample_has_every_measurement(client):
    sample = client.get("/samples/simulated").json()
    answer = client.post("/predict/compare", json={"source": sample["source"], "readings": sample["readings"]}).json()
    assert all(v is not None for v in answer["latest"].values())
    assert client.get("/history?source=simulated").json()["total"] == 1


def test_database_text_is_stored_as_text(client):
    name = "x'); DROP TABLE predictions; --"
    client.post("/predict/xgboost", json=body(HEATING, battery_id=name))
    assert client.get("/history").json()["items"][0]["battery_id"] == name


def test_a_broken_database_never_hides_a_prediction(client, monkeypatch, tmp_path):
    bad = tmp_path / "damaged.db"
    bad.write_text("this is not a database " * 100)
    monkeypatch.setattr(config, "DATABASE_FILE", bad)
    response = client.post("/predict/compare", json=body(HEATING))
    assert response.status_code == 200 and response.json()["history_id"] is None
    assert any("could not be saved" in n for n in response.json()["notes"])
    assert client.get("/history").status_code == 503
    assert client.get("/health").json()["status"] == "degraded"


def test_history_survives_a_restart(client):
    client.post("/predict/xgboost", json=body(HEATING, battery_id="kept"))
    with sqlite3.connect(config.DATABASE_FILE) as db:
        assert db.execute("SELECT battery_id FROM predictions").fetchall() == [("kept",)]
    db.close()


# --- Alerts -----------------------------------------------------------------------

def test_alerts_rise_at_once_and_clear_slowly():
    status = pd.Series([None, "Safe", "Warning", "Safe", "Safe", "Critical", "Safe", "Safe", "Safe", "Safe"], dtype=object)
    alerts = hold_alerts(status, clear_after=3)
    assert alerts.tolist() == [None, "Safe", "Warning", "Warning", "Warning", "Critical", "Critical", "Critical", "Safe", "Safe"]
    assert alert_changes(alerts) == [{"second": 1, "level": "Safe"}, {"second": 2, "level": "Warning"},
                                     {"second": 5, "level": "Critical"}, {"second": 8, "level": "Safe"}]


@pytest.mark.parametrize("sample", ["exp10", "exp45", "exp67"])
def test_the_steady_alert_is_never_lower_or_later_than_the_model(client, sample):
    order = {"Safe": 0, "Warning": 1, "Critical": 2}
    readings = client.get(f"/samples/{sample}").json()["readings"]
    answer = client.post("/predict/compare", json={"readings": readings}).json()
    for series in answer["series"]["models"].values():
        for status, alert in zip(series["status"], series["alert"]):
            assert (status is None) == (alert is None)
            assert status is None or order[alert] >= order[status]


# --- CSV files --------------------------------------------------------------------

def csv(header="temperature_c", rows=HEATING) -> bytes:
    return "\n".join([header, *map(str, rows)]).encode()


@pytest.mark.parametrize("content", [
    csv(), csv("Temperature (°C)"), b"\xef\xbb\xbf" + csv(), csv() + b"\r\n\r\n",
    csv("time_s,Voltage (V),Temp", [f"{i},3.7,{t}" for i, t in enumerate(HEATING)]),
    csv("time;temperature", [f"{i};{t}" for i, t in enumerate(HEATING)]),
])
def test_good_files_are_accepted_and_can_be_predicted(client, content):
    check = client.post("/data/check-csv", files={"file": ("cell.csv", content)}).json()
    assert check["valid"] and not check["problems"] and check["row_count"] == 60 and len(check["preview"]) == 10
    answer = client.post("/predict/compare", json={"source": "csv", "readings": check["readings"]})
    assert answer.status_code == 200
    assert answer.json()["models"] == client.post("/predict/compare", json=body(HEATING)).json()["models"]


@pytest.mark.parametrize("content,expected", [
    (b"", "not a readable"),
    (bytes(range(256)) * 20, "not a readable"),
    (csv(rows=HEATING[:10]), "At least 45 rows"),
    (csv("voltage_v"), "No temperature column"),
    (csv("temperature_f"), "No temperature column"),
    (csv("temp,temperature", [f"{t},{t}" for t in HEATING]), "Keep only one"),
    (csv(rows=[*HEATING[:5], "hot", *HEATING[6:]]), "Row 6 of the data is 'hot'"),
    (csv(rows=[*HEATING[:5], "", *HEATING[6:]]), "Row 6 of the data is empty"),
    (csv(rows=[*HEATING[:5], "inf", *HEATING[6:]]), "Row 6"),
    (csv(rows=[*HEATING[:5], 9999, *HEATING[6:]]), "Row 6"),
    (csv("time_s,temp", [f"{i * 5},{t}" for i, t in enumerate(HEATING)]), "1 second apart"),
    (csv("time_min,temp", [f"{i},{t}" for i, t in enumerate(HEATING)]), "not in seconds"),
    (csv("time_s", [f"{i},{t}" for i, t in enumerate(HEATING)]), "more values than"),
    (csv(rows=[*HEATING[:5], "30,31", *HEATING[6:]]), "do not fit the column names"),
])
def test_bad_files_are_refused_with_a_reason(content, expected):
    check = read_csv(content)
    assert not check["valid"] and check["readings"] == []
    assert any(expected in p for p in check["problems"]), check["problems"]


def test_very_large_files_are_refused(client):
    assert client.post("/data/check-csv", files={"file": ("big.csv", b"1" * 5_000_001)}).status_code == 413


# What demo_files/README.md promises: the alert changes of XGBoost, then of the LSTM.
DEMO_FILES = {
    "1_lab_cell_ignited.csv": ("Safe 40, Warning 486, Critical 626", "Safe 40, Warning 511, Critical 618"),
    "2_lab_cell_did_not_ignite.csv": ("Safe 40, Warning 578, Safe 630", "Safe 40, Warning 580, Safe 629"),
    "3_lab_models_disagree.csv": ("Safe 40, Warning 666, Safe 697, Warning 799, Critical 856",
                                  "Safe 40, Warning 648, Critical 699"),
    "4_simulated_normal_drive.csv": ("Safe 40", "Safe 40"),
    "5_bad_file_empty_value.csv": None,
}


@pytest.mark.parametrize("name,expected", DEMO_FILES.items())
def test_demo_files_show_what_their_guide_says(client, name, expected):
    check = client.post("/data/check-csv", files={"file": (name, (config.ROOT / "demo_files" / name).read_bytes())}).json()
    if expected is None:
        assert not check["valid"] and check["problems"] == ["temperature_c must be a number. Row 100 of the data is empty."]
        return
    assert check["valid"], check["problems"]
    models = client.post("/predict/compare", json={"readings": check["readings"], "source": "csv"}).json()["models"]
    shown = tuple(", ".join(f"{c['level']} {c['second']}" for c in models[m]["alert_changes"]) for m in ("xgboost", "lstm"))
    assert shown == expected


def test_demo_recordings_are_unchanged_and_were_not_used_for_training():
    split = pd.read_csv(config.ROOT / "datasets/processed/nist_split.csv").set_index("experiment_id")
    data = pd.read_csv(config.READINGS_FILE).query("before_event")
    assert {p.name for p in (config.ROOT / "demo_files").glob("*.csv")} == set(DEMO_FILES)
    for name, experiment in make_demo_files.LAB_FILES.items():
        assert split.loc[experiment, "fold"] == 1
        file = pd.read_csv(config.ROOT / "demo_files" / name)
        assert file["temperature_c"].tolist() == data.loc[data["experiment_id"] == experiment, "surface_temp_c"].tolist()


# --- Samples and model facts ------------------------------------------------------

def test_samples_are_labelled_and_were_not_used_for_training(client):
    split = pd.read_csv(config.ROOT / "datasets/processed/nist_split.csv").set_index("experiment_id")
    samples = client.get("/samples").json()
    assert len(samples) == 4
    for s in samples:
        assert s["is_live"] is False
        if s["source"] == "simulated":
            assert s["label"].startswith("SIMULATED DATA")
        else:
            assert s["label"].startswith("SAMPLE DATA") and split.loc[int(s["id"][3:]), "fold"] == 1
        assert len(client.get(f"/samples/{s['id']}").json()["readings"]) >= 45
    assert client.get("/samples/unknown").status_code == 404


def test_model_facts_come_from_the_saved_files(client):
    info = client.get("/model-info").json()
    for name in ("xgboost", "lstm"):
        saved = json.loads((config.ROOT / f"{name}_model/saved_model/model_config.json").read_text())
        assert info["models"][name]["available"] and info["models"][name]["settings"] == saved["settings"]
        assert sum(g["readings"] for g in info["models"][name]["calibration"]) == 52_296
    assert info["readings_needed"] == xgboost.min_readings() == config.MIN_READINGS >= lstm.min_readings()

    comparison = client.get("/model-comparison").json()
    for name, file in (("XGBoost", "xgboost_results.json"), ("LSTM", "lstm_results.json")):
        own = json.loads((config.METRICS_DIR / file).read_text())["test_set"][name]
        assert comparison["scores"]["test_set"][name]["recall"] == pytest.approx(own["recall"], abs=1e-3)
    assert all(comparison.values())


def test_only_the_dashboard_may_call_from_a_browser(client):
    def allowed(origin):
        return client.get("/health", headers={"Origin": origin}).headers.get("access-control-allow-origin")
    assert allowed("http://localhost:5173") == "http://localhost:5173"
    assert allowed("https://example.com") is None
