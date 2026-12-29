# The simulated vehicle page

This page shows how the project could read a car battery through a Bluetooth adapter. **There is no car and no adapter. A program plays both, and every value on the page is invented.** We had no EV to test with.

## Show it

1. Start the project with `python run.py`. If it was already running, stop it first with `Ctrl+C`.
2. Open **Simulated vehicle** in the menu.
3. Keep **Extra battery sensor** and press **Connect to simulated car**.
4. After 45 readings, both models start. At 10× speed this takes about 5 seconds.
5. Press **Overheat the simulated battery** and choose 30× speed. After about 25 seconds the simulated battery reaches thermal runaway. On the way, both models go from Safe to Warning to Critical.
6. Connect again with **The car's own sensor** and repeat. This time there is no warning, and the page says **Risk unknown**. The next section explains why.

## Why the car's own sensor gives no warning

The [published codes for the Hyundai Kona EV and Kia Niro EV](https://github.com/JejuSoul/OBD-PIDs-for-HKMC-EVs) send each battery temperature as one signed byte. One signed byte cannot hold more than 127 °C.

In our 11 test recordings with an ignition, the models first warned between 134 and 165 °C. We limited those recordings to 127 °C and ran the models again: **both models missed all 11 ignitions.**

So our models could not warn of a runaway in such a car, even if everything else worked. When the sensor is at its limit, the page shows "Risk unknown" and never "Safe".

The extra sensor exists only in our simulation. It lets the models react, so that the whole page can be shown.

## How it works

```
Simulated car  ->  simulated adapter  ->  decoder  ->  both models  ->  dashboard
invented values    text messages like     numbers      as for any       asks once
                   a real ELM327                       recording        per second
```

| Part | Real or invented |
|---|---|
| Voltage, current and temperatures | Invented |
| The heating | Invented, but about as fast as in our lab recordings (0.27 °C per second from 40 to 100 °C; the middle lab value is 0.30) |
| Request `220101` and the position of each value in the answer | From the published Kona and Niro list |
| Request `22FE01` for the extra sensor | Invented |
| Decoding the messages, both models, alerts and charts | The real program |
| Internal resistance | An estimate, from how much the voltage drops when the current rises. No car value is used |

The code is in `backend/services/vehicle.py` and `backend/routes/vehicle.py`. The page is `frontend/src/pages/SimulatedVehicle.jsx`.

A recording holds at most 30 minutes. It is not saved to the history. The simulated car waits while the page is closed.

## What a real car would need

1. An EV whose battery codes are known. They differ between models and can change with a software update.
2. A Bluetooth ELM327 adapter, and code that sends the same requests through it. That code would replace `SimulatedAdapter`.
3. Reading once per second from a real clock instead of simulated time.
4. **Models trained on that battery type,** with temperatures that its sensors can really report.
5. Testing on a healthy car, reading only. Never heat, open or overload a battery to test this.

## What was tested

- 37 automatic tests: `python -m pytest tests/test_vehicle.py`. They include a message worked out by hand and 12 kinds of broken answers, none of which became a reading.
- In one browser: both sensors, connecting, overheating, disconnecting, leaving and reopening the page, phone size, and a backend that was stopped and started again.

**Not tested: any real car or adapter.** The warning times on this page come from invented values, so they say nothing about how good the models are. The real results are in [Phase 7](phase7_comparison.md).

## If someone asks about live data

> "This page is a simulation. The messages have the same format as those published for two real cars, and our program decodes them. We have not connected a real car. We also found that such a car reports at most 127 °C, which is too low for our models, so they would first need training for that battery and its sensors."
