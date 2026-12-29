"""End-to-end checks: starts the real program with run.py and talks to it like a browser does.
    python -m pytest tests/test_system.py

They use a temporary history and a free port, so your own history stays untouched.
"""
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
httpx = pytest.importorskip("httpx")
pytest.importorskip("torch", reason="PyTorch is not installed")
from backend.config import METRICS_DIR, READINGS_FILE  # noqa: E402

TEST_FOLD = 1
if not (ROOT / "frontend/dist/index.html").is_file() and not shutil.which("npm"):
    pytest.skip("The dashboard is not built and Node.js is not installed", allow_module_level=True)


class Program:
    """The project, started the way a user starts it."""

    def __init__(self, folder: Path):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.log = folder / "output.txt"
        self.environment = os.environ | {"THERMAL_HISTORY_DB": str(folder / "history.db"), "PYTHONUNBUFFERED": "1"}
        self.command = [sys.executable, str(ROOT / "run.py"), "--no-browser", "--port", str(self.port)]
        self.process = None

    def start(self) -> None:
        with self.log.open("w") as log:
            self.process = subprocess.Popen(self.command, cwd=self.log.parent, env=self.environment,
                                            stdout=log, stderr=subprocess.STDOUT)
        for _ in range(600):            # up to two minutes, because the first start also builds the dashboard
            assert self.process.poll() is None, self.log.read_text(errors="replace")
            try:
                return httpx.get(f"{self.url}/health", timeout=2).raise_for_status()
            except httpx.TransportError:
                time.sleep(0.2)
        pytest.fail(f"The program did not start:\n{self.log.read_text(errors='replace')}")

    def stop(self) -> None:
        self.process.terminate()
        self.process.wait(timeout=20)


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    running = Program(tmp_path_factory.mktemp("system"))
    running.start()
    yield running
    running.stop()


@pytest.fixture(scope="module")
def web(program):
    with httpx.Client(base_url=program.url, timeout=60) as client:
        yield client


@pytest.fixture(scope="module")
def recordings() -> dict[int, list[float]]:
    """All 15 test recordings, which the final models never saw in training."""
    test_ids = pd.read_csv(METRICS_DIR / "xgboost_predictions.csv").query("fold == @TEST_FOLD")["experiment_id"].unique()
    rows = pd.read_csv(READINGS_FILE).query("before_event")          # nothing after ignition
    found = {int(i): rows.loc[rows["experiment_id"] == i, "surface_temp_c"].tolist() for i in test_ids}
    assert len(found) == 15
    return found


def as_readings(temperatures) -> list[dict]:
    return [{"temperature_c": t} for t in temperatures]


# --- 1, 2, 3 and 7: each model alone, both together, and the reported results --------

@pytest.mark.parametrize("name", ["xgboost", "lstm"])
def test_every_test_recording_gives_the_reported_predictions(web, recordings, name):
    """Four at a time, through the running program, against the predictions saved during the evaluation."""
    saved = pd.read_csv(METRICS_DIR / f"{name}_predictions.csv").query("fold == @TEST_FOLD")

    def ask(experiment):
        request = {"readings": as_readings(recordings[experiment]), "save_to_history": False}
        response = web.post(f"/predict/{name}", json=request)
        assert response.status_code == 200, response.text
        return experiment, response.json()

    with ThreadPoolExecutor(4) as pool:
        answers = dict(pool.map(ask, recordings))
    compared = 0
    for experiment, answer in answers.items():
        assert list(answer["models"]) == [name]                  # the other model is not involved
        shown = pd.DataFrame(answer["series"]["models"][name], index=answer["series"]["second"])
        expected = saved[saved["experiment_id"] == experiment].set_index("time_s")
        shown = shown.loc[expected.index]
        # The program shows the score with 1 decimal and the 1-minute chance with 4.
        np.testing.assert_allclose(shown["risk_score"].astype(float), expected["probability_warning"] * 100, atol=0.061)
        np.testing.assert_allclose(shown["probability_60s"].astype(float), expected["probability_critical"], atol=0.00016)
        compared += len(expected)
    assert compared == len(saved) > 9_000


def test_both_together_equal_each_model_alone(web, recordings):
    for temperatures in recordings.values():
        request = {"readings": as_readings(temperatures), "save_to_history": False}
        both = web.post("/predict/compare", json=request).json()
        for name in ("xgboost", "lstm"):
            alone = web.post(f"/predict/{name}", json=request).json()
            assert both["models"][name] == alone["models"][name]
            assert both["series"]["models"][name] == alone["series"]["models"][name]


# --- 4: CSV files --------------------------------------------------------------------

def test_a_csv_file_gives_the_same_answer_as_the_recording(web, recordings, tmp_path):
    experiment, temperatures = next(iter(recordings.items()))
    file = tmp_path / "my battery.csv"
    pd.DataFrame({"Time (s)": range(len(temperatures)), "Temperature (°C)": temperatures}).to_csv(file, index=False)
    check = web.post("/data/check-csv", files={"file": (file.name, file.read_bytes(), "text/csv")}).json()
    assert check["valid"] and check["row_count"] == len(temperatures), check["problems"]

    uploaded = web.post("/predict/compare", json={"readings": check["readings"], "source": "csv", "battery_id": "my battery"}).json()
    direct = web.post("/predict/compare", json={"readings": as_readings(temperatures), "save_to_history": False}).json()
    assert uploaded["models"] == direct["models"] and uploaded["overall"] == direct["overall"]

    newest = web.get("/history", params={"limit": 1}).json()["items"][0]
    assert newest["battery_id"] == "my battery" and newest["source"] == "csv"
    assert newest["overall_alert"] == uploaded["overall"]["alert"]


# --- 5: missing and invalid values ---------------------------------------------------

@pytest.mark.parametrize("change,reason", [
    (lambda r: r[20].pop("temperature_c"), "temperature_c"),
    (lambda r: r[20].update(temperature_c=None), "temperature_c"),
    (lambda r: r[20].update(temperature_c="hot"), "temperature_c"),
    (lambda r: r[20].update(temperature_c=5000), "temperature_c"),
    (lambda r: r.__delitem__(slice(10, None)), "at least 45"),
    (lambda r: r.clear(), "at least 45"),
])
def test_bad_values_are_refused_and_the_program_keeps_working(web, change, reason):
    readings = as_readings([25.0] * 60)
    change(readings)
    response = web.post("/predict/compare", json={"readings": readings})
    assert response.status_code == 422 and reason in response.json()["detail"], response.text
    good = web.post("/predict/compare", json={"readings": as_readings([25.0] * 60), "save_to_history": False})
    assert good.json()["overall"]["alert"] == "Safe"


@pytest.mark.parametrize("content", [b"", b"temperature_c\n25\n26\n", b"temperature_c\n" + b"25\n" * 30 + b"\n,\nhot\n" + b"25\n" * 30,
                                     b"time_s,temperature_c\n" + b"".join(b"%d,25\n" % (2 * i) for i in range(60)), b"\x89PNG\r\n\x1a\n\x00\x00"])
def test_bad_files_are_refused_with_a_reason(web, content):
    check = web.post("/data/check-csv", files={"file": ("bad.csv", content)}).json()
    assert not check["valid"] and check["problems"] and check["readings"] == []


# --- 6: the dashboard ----------------------------------------------------------------

def test_the_dashboard_and_the_backend_share_one_address(web):
    page = web.get("/")
    assert page.headers["content-type"].startswith("text/html") and page.headers["cache-control"] == "no-cache"
    files = re.findall(r'(?:src|href)="(?:\./)?(/?assets/[^"]+)"', page.text)
    assert {Path(f).suffix for f in files} == {".js", ".css"}
    for file in files:
        answer = web.get(file)
        assert answer.status_code == 200
        assert answer.headers["content-type"].startswith("text/javascript" if file.endswith(".js") else "text/css")
        assert "127.0.0.1:8000" not in answer.text            # it must also work on another port
    assert web.get("/assets/../../../run.py").status_code == 404
    assert web.get("/assets/%2e%2e/%2e%2e/package.json").status_code == 404


def test_everything_the_dashboard_loads_is_there(web):
    assert web.get("/health").json()["status"] == "ok"
    for path in ("/model-info", "/model-comparison", "/history", "/samples"):
        assert web.get(path).status_code == 200
    for sample in web.get("/samples").json():
        full = web.get(f"/samples/{sample['id']}").json()
        answer = web.post("/predict/compare", json={"readings": full["readings"], "save_to_history": False}).json()
        assert {m["alert"] for m in answer["models"].values()} <= {"Safe", "Warning", "Critical"}


# --- 8: starting and stopping --------------------------------------------------------

def test_a_second_start_finds_the_running_program(program, web):
    second = subprocess.run(program.command, capture_output=True, text=True, timeout=60, env=program.environment)
    assert second.returncode == 0 and "Already running" in second.stdout
    assert web.get("/health").status_code == 200


def test_a_port_used_by_something_else_is_explained():
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        result = subprocess.run([sys.executable, str(ROOT / "run.py"), "--no-browser", "--port", str(port)],
                                capture_output=True, text=True, timeout=60)
    assert result.returncode == 1 and "used by another program" in result.stderr
    assert "Traceback" not in result.stderr


def test_history_survives_a_restart(program):
    """Runs last, because it restarts the program."""
    request = {"readings": as_readings([25.0] * 60), "battery_id": "before the restart"}
    saved = httpx.post(f"{program.url}/predict/compare", json=request, timeout=60).json()["history_id"]
    program.stop()
    program.start()
    newest = httpx.get(f"{program.url}/history", params={"limit": 1}, timeout=60).json()["items"][0]
    assert newest["id"] == saved and newest["battery_id"] == "before the restart"
