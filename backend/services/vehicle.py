"""A simulated EV behind a simulated Bluetooth adapter, and the code that reads it.

    SimulatedCar      invented battery behaviour
    SimulatedAdapter  answers requests in the text format of an ELM327 adapter
    read_battery()    sends the requests and turns the answers into numbers
    LiveSession       one reading per second, for the "Simulated vehicle" page

Request 220101 and its byte positions are those published for the Hyundai Kona EV and Kia Niro EV:
https://github.com/JejuSoul/OBD-PIDs-for-HKMC-EVs
For a real car, only SimulatedAdapter would be replaced. That has not been tried on any car or adapter.
"""
import math
import random
import threading
import time

from backend.config import MAX_LIVE_READINGS

BATTERY_REQUEST = "220101"
EXTRA_SENSOR_REQUEST = "22FE01"      # made up for this simulation. No car answers it
HIGHEST_CAR_VALUE = 127              # one signed byte cannot hold more
CELLS = 98                           # in a row, as in the 64 kWh Kona
WAIT_AT_MOST_S = 3                   # the simulated car pauses when nobody is watching
RESISTANCE_WINDOW = 60

LABEL = "SIMULATED VEHICLE: invented values from a software adapter, not a real car"
SENSOR_NOTES = {
    "car": "This car sends whole degrees and cannot report more than 127 °C. In the lab tests, our models first warned "
           "between 134 and 165 °C, so do not expect a warning with this sensor.",
    "extra": "The extra sensor is made up. It sends tenths of a degree and can go far above 127 °C. "
             "The published Kona and Niro codes have nothing like it.",
}


class BadAnswer(ValueError):
    """The adapter's answer cannot be used."""


# --- The simulated car -----------------------------------------------------------------

class SimulatedCar:
    """Smooth invented behaviour. The heating looks like our lab tests, so the models can react to it."""

    def __init__(self):
        self.random = random.Random(42)
        self.second = 0
        self.hottest = 31.0
        self.step(heating=False)

    def step(self, heating: bool) -> None:
        self.second += 1
        s, t = self.second, self.hottest
        heater = 0.36 if heating else 0.0
        cooling = (t - 30) / 420
        own_heat = 0.02 * math.exp((min(t, 300) - 130) / 18)           # a hot cell heats itself, faster and faster
        self.hottest = t + 0.012 + heater + own_heat - cooling
        damage = 1 / (1 + math.exp((150 - t) / 8))
        self.current = 35 + 25 * math.sin(s / 35) + 12 * math.sin(s / 11)    # above 0: the battery gives power
        self.resistance_mohm = 90 + 200 * damage
        self.voltage = 356 - 0.004 * s - self.current * self.resistance_mohm / 1000 - 3 * damage
        self.lowest_cell_v = self.voltage / CELLS - 0.01 - 1.5 * damage

    @property
    def runaway(self) -> bool:
        return self.hottest >= 230


# --- The simulated adapter ---------------------------------------------------------------

def as_frames(message: bytes) -> str:
    """Splits a message into CAN frames of 8 bytes, the way an ELM327 prints them."""
    if len(message) <= 7:
        frames = [bytes([len(message)]) + message]
    else:
        frames = [bytes([0x10 | len(message) >> 8, len(message) & 0xFF]) + message[:6]]
        for number, start in enumerate(range(6, len(message), 7), start=1):
            frames.append(bytes([0x20 | number % 16]) + message[start:start + 7])
    return "\r".join("7EC " + frame.ljust(8, b"\x00").hex(" ").upper() for frame in frames) + "\r\r>"


class SimulatedAdapter:
    def __init__(self, car: SimulatedCar):
        self.car = car

    def ask(self, command: str) -> str:
        if command == "ATZ":
            return "ELM327 v1.5 (simulated)\r\r>"
        if command.startswith("AT"):
            return "OK\r\r>"
        if command == BATTERY_REQUEST:
            return as_frames(bytes.fromhex("620101") + self.battery_bytes())
        if command == EXTRA_SENSOR_REQUEST:
            tenths = round((self.car.hottest + self.car.random.gauss(0, 0.05)) * 10)
            return as_frames(bytes.fromhex("62FE01") + tenths.to_bytes(2, "big", signed=True))
        return "NO DATA\r\r>"

    def battery_bytes(self) -> bytes:
        car, data = self.car, bytearray(59)
        others = 32 + 0.15 * (car.hottest - 32)
        temperatures = [car.hottest, others, car.hottest, others, others - 1, others - 1]   # highest, lowest, modules 1 to 4
        temperatures[1] = min(temperatures)
        data[10:12] = round(car.current * 10).to_bytes(2, "big", signed=True)
        data[12:14] = round(car.voltage * 10).to_bytes(2, "big")
        for position, value in enumerate(temperatures, start=14):
            data[position:position + 1] = min(round(value), HIGHEST_CAR_VALUE).to_bytes(1, "big", signed=True)
        data[23], data[24] = round(car.voltage / CELLS * 50 + 0.5), 12
        data[25], data[26] = max(0, round(car.lowest_cell_v * 50)), 41
        return bytes(data)


# --- Reading the answers -------------------------------------------------------------------

def join_frames(text: str, request: str) -> bytes:
    """The data bytes of an answer, without the repeated request at the front."""
    lines = [line.split() for line in text.replace(">", "").split("\r") if line.strip()]
    try:
        frames = [bytes.fromhex("".join(line[1:])) for line in lines if line[0] == "7EC"]
        kind = frames[0][0] >> 4
        if kind == 0:
            message = frames[0][1:1 + frames[0][0]]
        else:
            length = (frames[0][0] & 0x0F) << 8 | frames[0][1]
            if kind != 1 or [f[0] for f in frames[1:]] != [0x20 | n % 16 for n in range(1, len(frames))]:
                raise BadAnswer("A part of the car's answer is missing.")
            message = (frames[0][2:] + b"".join(f[1:] for f in frames[1:]))[:length]
            if len(message) < length:
                raise BadAnswer("A part of the car's answer is missing.")
    except (ValueError, IndexError) as error:
        if isinstance(error, BadAnswer):
            raise
        raise BadAnswer("The adapter did not send battery data.") from error
    expected = bytes([int(request[:2], 16) + 0x40]) + bytes.fromhex(request[2:])      # 22 01 01 is answered with 62 01 01
    if not message.startswith(expected):
        raise BadAnswer("The car answered a different question.")
    return message[len(expected):]


def signed(data: bytes) -> int:
    return int.from_bytes(data, "big", signed=True)


def read_battery(adapter, sensor: str) -> tuple[dict, list[dict]]:
    """One reading, and the texts that were exchanged with the adapter."""
    exchange = []

    def ask(request: str) -> bytes:
        text = adapter.ask(request)
        exchange.append({"sent": request, "received": text.replace("\r", "\n").strip("\n >")})
        return join_frames(text, request)

    data = ask(BATTERY_REQUEST)
    if len(data) < 27:
        raise BadAnswer("The car's answer is too short.")
    reading = {
        "temperature_c": float(signed(data[14:15])),
        "current_a": signed(data[10:12]) / 10,
        "voltage_v": int.from_bytes(data[12:14], "big") / 10,
        "lowest_temperature_c": float(signed(data[15:16])),
        "highest_cell_v": data[23] / 50,
        "lowest_cell_v": data[25] / 50,
    }
    if sensor == "extra":
        reading["temperature_c"] = signed(ask(EXTRA_SENSOR_REQUEST)[:2]) / 10
    return reading, exchange


def estimate_resistance(readings: list[dict]) -> float | None:
    """Internal resistance in mΩ, from how much the voltage drops when the current rises. None if that is unclear."""
    recent = readings[-RESISTANCE_WINDOW:]
    if len(recent) < RESISTANCE_WINDOW // 2:
        return None
    current = [r["current_a"] for r in recent]
    voltage = [r["voltage_v"] for r in recent]
    middle_a, middle_v = sum(current) / len(recent), sum(voltage) / len(recent)
    spread = sum((a - middle_a) ** 2 for a in current)
    if spread / len(recent) < 5 ** 2:           # the current must change by at least a few ampere
        return None
    slope = sum((a - middle_a) * (v - middle_v) for a, v in zip(current, voltage)) / spread
    return round(-slope * 1000, 1) if slope < 0 else None


# --- The live session -------------------------------------------------------------------------

class LiveSession:
    """Keeps the readings. Time passes only while someone asks for the state, `speed` times faster than a clock."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()
        self.clear()

    def clear(self) -> None:
        self.state, self.reason = "off", None
        self.speed, self.sensor, self.heating = 10, "extra", False
        self.readings, self.exchange = [], []

    def connect(self, sensor: str, speed: int) -> None:
        with self.lock:
            self.clear()
            self.state, self.sensor, self.speed = "running", sensor, speed
            self.car = SimulatedCar()
            self.adapter = SimulatedAdapter(self.car)
            for command in ("ATZ", "ATE0", "ATH1", "ATSP6", "ATSH7E4"):      # restart, no echo, show ids, CAN bus, ask the battery
                self.adapter.ask(command)
            self.waiting_s, self.last_time = 1.0, self.clock()
            self.read_new_seconds()

    def control(self, heating: bool | None, speed: int | None) -> bool:
        """False if no car is connected."""
        with self.lock:
            self.read_new_seconds()
            if self.state != "running":
                return False
            self.heating = self.heating if heating is None else heating
            self.speed = speed or self.speed
            return True

    def disconnect(self) -> None:
        with self.lock:
            self.read_new_seconds()
            if self.state == "running":
                self.end("You disconnected.")

    def snapshot(self) -> dict:
        with self.lock:
            self.read_new_seconds()
            return {"state": self.state, "reason": self.reason, "speed": self.speed, "sensor": self.sensor,
                    "heating": self.heating, "readings": list(self.readings), "exchange": list(self.exchange)}

    def end(self, reason: str) -> None:
        self.state, self.reason, self.heating = "ended", reason, False

    def read_new_seconds(self) -> None:
        if self.state != "running":
            return
        now = self.clock()
        self.waiting_s += min(now - self.last_time, WAIT_AT_MOST_S) * self.speed
        self.last_time = now
        while self.waiting_s >= 1 and self.state == "running":
            self.waiting_s -= 1
            try:
                reading, self.exchange = read_battery(self.adapter, self.sensor)
            except BadAnswer as error:
                return self.end(str(error))
            self.readings.append(reading)
            reading["internal_resistance_mohm"] = estimate_resistance(self.readings)
            self.car.step(self.heating)
            if self.car.runaway:
                self.end("The simulated battery reached thermal runaway, so the recording stops here.")
            elif len(self.readings) >= MAX_LIVE_READINGS:
                self.end(f"The recording is full. It holds {MAX_LIVE_READINGS // 60} minutes of driving.")


session = LiveSession()
