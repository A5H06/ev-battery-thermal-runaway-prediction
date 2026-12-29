"""Tests of the simulated vehicle. Run from the project folder: python -m pytest tests/test_vehicle.py

They show that the program works. They do not show that it works with a real car or adapter.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient  # noqa: E402

from backend import config  # noqa: E402
from backend.main import app  # noqa: E402
from backend.services import vehicle  # noqa: E402
from backend.services.vehicle import BadAnswer, LiveSession, SimulatedAdapter, SimulatedCar  # noqa: E402


class Clock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture(scope="module")
def server():
    with TestClient(app) as client:
        yield client


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(vehicle, "session", LiveSession(clock))
    return clock


@pytest.fixture
def client(server, clock, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_FILE", tmp_path / "history.db")
    return server


def drive(clock, seconds: float, step: float = 1.0) -> dict:
    """Lets real time pass while somebody watches."""
    for _ in range(round(seconds / step)):
        clock.now += step
        now = vehicle.session.snapshot()
    return now


# --- Reading the adapter ------------------------------------------------------------------

def answer_with(**bytes_at) -> str:
    data = bytearray(59)
    for position, value in bytes_at.items():
        data[int(position[1:])] = value
    return vehicle.as_frames(bytes.fromhex("620101") + bytes(data))


class FixedAdapter:
    def __init__(self, text: str):
        self.text = text

    def ask(self, _: str) -> str:
        return self.text


def test_a_message_worked_out_by_hand_is_decoded():
    """The positions come from the published Kona and Niro list: K=10 L=11 M=12 N=13 O=14 P=15 X=23 Z=25."""
    text = answer_with(p10=0xFF, p11=0x38, p12=0x0E, p13=0x10, p14=0x23, p15=0xFB, p23=0xB7, p25=0xB5)
    reading, exchange = vehicle.read_battery(FixedAdapter(text), "car")
    assert reading == {"current_a": -20.0, "voltage_v": 360.0, "temperature_c": 35.0, "lowest_temperature_c": -5.0,
                       "highest_cell_v": 3.66, "lowest_cell_v": 3.62}
    assert exchange[0]["sent"] == "220101" and exchange[0]["received"].startswith("7EC 10 3E 62 01 01")


GOOD = answer_with(p14=30)
LINES = GOOD.split("\r")


@pytest.mark.parametrize("text", [
    "", "NO DATA\r\r>", "CAN ERROR\r\r>", "?\r\r>", "UNABLE TO CONNECT\r\r>",
    "\r".join(LINES[:3] + LINES[4:]),                       # one frame lost
    "\r".join(LINES[:4]),                                   # the end is lost
    "\r".join([LINES[0], LINES[2], LINES[1], *LINES[3:]]),  # wrong order
    GOOD.replace("62 01 01", "62 01 05"),                   # the answer to another question
    "7EC 03 7F 22 31 00 00 00 00\r\r>",                     # the car refuses the request
    GOOD.replace("7EC 21 00", "7EC 21 0G"),
    vehicle.as_frames(bytes.fromhex("62010105")),            # too short
])
def test_broken_answers_are_never_turned_into_a_reading(text):
    with pytest.raises(BadAnswer):
        vehicle.read_battery(FixedAdapter(text), "car")


@pytest.mark.parametrize("hottest", [-20.4, 31.6, 99.5, 126.9, 128.0, 250.0])
def test_what_the_simulated_car_sends_is_what_we_read(hottest):
    car = SimulatedCar()
    car.hottest = hottest
    adapter = SimulatedAdapter(car)
    own, _ = vehicle.read_battery(adapter, "car")
    extra, _ = vehicle.read_battery(adapter, "extra")
    assert own["temperature_c"] == min(round(hottest), 127)
    assert extra["temperature_c"] == pytest.approx(hottest, abs=0.4)
    assert own["voltage_v"] == pytest.approx(car.voltage, abs=0.051)
    assert own["current_a"] == pytest.approx(car.current, abs=0.051)


def test_resistance_needs_a_changing_current():
    amps = [10 + 3 * (s % 20) for s in range(60)]
    varied = [{"current_a": a, "voltage_v": 360 - 0.09 * a} for a in amps]
    assert vehicle.estimate_resistance(varied) == pytest.approx(90)
    assert vehicle.estimate_resistance([{"current_a": 20, "voltage_v": 358.2}] * 60) is None
    assert vehicle.estimate_resistance(varied[:20]) is None


def test_estimated_resistance_is_close_to_the_simulated_one(clock):
    vehicle.session.connect("extra", 10)
    values = [r["internal_resistance_mohm"] for r in drive(clock, 40)["readings"]]
    given = [v for v in values if v is not None]
    assert given and all(75 < v < 105 for v in given)        # the car uses 90


# --- Time ---------------------------------------------------------------------------------

def test_one_reading_per_simulated_second_however_often_we_ask(clock):
    vehicle.session.connect("extra", 10)
    first = drive(clock, 20, step=0.05)["readings"]
    vehicle.session.connect("extra", 10)
    second = drive(clock, 20, step=1)["readings"]
    assert abs(len(first) - 201) <= 1 and len(second) == 201
    assert first[:200] == second[:200]


def test_the_car_waits_when_nobody_watches(clock):
    vehicle.session.connect("extra", 10)
    before = len(drive(clock, 5)["readings"])
    clock.now += 3600
    assert len(vehicle.session.snapshot()["readings"]) == before + vehicle.WAIT_AT_MOST_S * 10


def test_changing_the_speed_does_not_change_the_past(clock):
    vehicle.session.connect("extra", 1)
    clock.now += 2
    assert vehicle.session.control(None, 30)
    assert len(vehicle.session.snapshot()["readings"]) == 3


def test_a_calm_drive_stops_when_the_recording_is_full(clock):
    vehicle.session.connect("extra", 30)
    now = drive(clock, 70)
    assert now["state"] == "ended" and "full" in now["reason"]
    assert len(now["readings"]) == config.MAX_LIVE_READINGS
    assert max(r["temperature_c"] for r in now["readings"]) < 45


def test_a_lost_connection_ends_the_recording_and_keeps_it(clock):
    vehicle.session.connect("extra", 10)
    before = drive(clock, 5)["readings"]
    vehicle.session.adapter = FixedAdapter("UNABLE TO CONNECT\r\r>")
    now = drive(clock, 5)
    assert (now["state"], now["reason"]) == ("ended", "The adapter did not send battery data.")
    assert now["readings"] == before


# --- The endpoints --------------------------------------------------------------------------

def test_every_answer_says_it_is_simulated_and_nothing_is_saved(client, clock):
    answers = [client.get("/vehicle"), client.post("/vehicle/connect", json={}), client.post("/vehicle/control", json={"heating": True})]
    drive(clock, 10)
    answers += [client.get("/vehicle"), client.post("/vehicle/disconnect")]
    for response in answers:
        assert response.status_code == 200
        assert response.json()["is_simulated"] is True and "SIMULATED" in response.json()["label"]
    assert [a.json()["state"] for a in answers] == ["off", "running", "running", "running", "ended"]
    assert answers[3].json()["answer"]["source"] == "simulated"
    assert client.get("/history").json()["total"] == 0


def test_no_prediction_before_there_are_enough_readings(client, clock):
    client.post("/vehicle/connect", json={"speed": 1})
    for _ in range(43):
        clock.now += 1
        now = client.get("/vehicle").json()
    assert now["reading_count"] == 44 and now["answer"] is None and now["latest"]["temperature_c"] > 25
    clock.now += 1
    assert client.get("/vehicle").json()["answer"]["reading_count"] == config.MIN_READINGS


def overheat(client, clock, sensor: str) -> dict:
    client.post("/vehicle/connect", json={"sensor": sensor, "speed": 30})
    drive(clock, 4)
    client.post("/vehicle/control", json={"heating": True})
    drive(clock, 60)
    return client.get("/vehicle").json()


def test_overheating_with_the_extra_sensor_ends_critical_in_both_models(client, clock):
    now = overheat(client, clock, "extra")
    assert now["state"] == "ended" and "thermal runaway" in now["reason"] and now["heating"] is False
    for model in now["answer"]["models"].values():
        assert [c["level"] for c in model["alert_changes"]] == ["Safe", "Warning", "Critical"]
    assert now["sensor_at_limit"] is False


def test_the_cars_own_sensor_stops_at_127_and_that_is_explained(client, clock):
    now = overheat(client, clock, "car")
    assert now["state"] == "ended" and "thermal runaway" in now["reason"]
    assert max(now["answer"]["series"]["temperature_c"]) == 127
    assert "do not expect a warning" in now["sensor_note"]
    assert now["sensor_at_limit"] is True              # the page then shows "Risk unknown" instead of "Safe"
    for model in now["answer"]["models"].values():
        assert [c["level"] for c in model["alert_changes"]] == ["Safe"]


def test_a_calm_drive_stays_safe(client, clock):
    client.post("/vehicle/connect", json={"speed": 30})
    drive(clock, 40)
    for model in client.get("/vehicle").json()["answer"]["models"].values():
        assert [c["level"] for c in model["alert_changes"]] == ["Safe"]


def test_connecting_again_starts_from_zero(client, clock):
    overheat(client, clock, "extra")
    now = client.post("/vehicle/connect", json={"sensor": "car", "speed": 1}).json()
    assert (now["state"], now["reading_count"], now["sensor"], now["reason"]) == ("running", 1, "car", None)


@pytest.mark.parametrize("path,body,code", [
    ("control", {"heating": True}, 409), ("connect", {"speed": 7}, 422), ("connect", {"sensor": "real"}, 422),
    ("connect", {"address": "COM5"}, 422), ("control", {"heat": True}, 422),
])
def test_bad_requests_are_refused(client, path, body, code):
    response = client.post(f"/vehicle/{path}", json=body)
    assert response.status_code == code and isinstance(response.json()["detail"], str)
