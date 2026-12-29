# Testing the models on data from other laboratories

Our models learned from one laboratory (NIST). This page shows what happens with data from two others. The models and alarm levels were not changed, and this data must never be used to tune them.

## Short answer

**The models do not carry over to other cells yet.**

| | What happened |
|---|---|
| Sheffield, 26 heated cells | Every cell got an alarm before runaway, but far too early. The first Critical alert, which should mean "within 1 minute", came more than 6 minutes early in a typical test |
| Driving cell, usual sensor | **Both models missed the runaway.** The risk score never went above 0.5 out of 100 |
| Driving cell, hottest sensor | Both models warned, but only 44 s (XGBoost) and 60 s (LSTM) before runaway |
| Driving cell that did not run away | No false alarm |

## The datasets

| | Sheffield heating tests | Driving cell |
|---|---|---|
| Source | University of Sheffield and King's College London | TU Clausthal |
| Cells | 23 tests of 18650 and 4 of 26650, all LFP, fully charged | 46 Ah Kokam pouch cell, 2 tests |
| Heating | Wire around the cell, 40 or 80 W | Heating plate, during a driving cycle |
| Measured | Temperature, heat flux, mass | Temperature, voltage, current |
| Outcome | All ran away | Even heating: ran away. Local heating: did not |
| Licence | CC BY 4.0 | CC BY 4.0 |
| Link | https://doi.org/10.15131/shef.data.29836850 | https://zenodo.org/records/13903526 |

Downloaded on 2026-12-28. Every file matches the checksum its publisher gives.

## Results

**Sheffield (26 tests)**

| | XGBoost | LSTM |
|---|---|---|
| Cells with an alarm before runaway | 26 of 26 | 26 of 26 |
| First Warning before runaway (median) | 434 s | 459 s |
| First Critical before runaway (median) | 375 s | 432 s |
| First Critical within 60 s of runaway | 0 of 26 | 0 of 26 |
| Alarm readings that were really within 180 s of runaway | 40% | 39% |

On our own NIST test data, the typical first warning came about 190 to 200 s before ignition.

**Driving cell**

| Recording | XGBoost | LSTM |
|---|---|---|
| Even heating, sensor T_1 (at most 109 °C before runaway) | No alarm | No alarm |
| Even heating, sensor T_3 (at most 177 °C) | Warning 44 s before, Critical 13 s before | Warning 60 s before, Critical 49 s before |
| Local heating (at most 69 °C) | No alarm, correct | No alarm, correct |

## Why this probably happens

- **Different chemistry.** Our NIST cells (NCA and NMC) ignited at a surface temperature of about 187 °C. The LFP cells from Sheffield passed 300 °C first. The models see 180 °C and expect ignition.
- **Different sensor position.** The Sheffield sensor sits near the heating wire and jumps by more than 20 °C per second in some tests when the heater starts.
- **A larger cell hides the danger.** In the driving cell, one spot reached 177 °C while the usual sensor showed 109 °C. One surface sensor is not enough for a large cell.
- **The models use temperature only.** They cannot use the voltage and current of the driving cell.

These are explanations that fit the data. We did not test them separately.

**The page does not always warn you.** It can say "The latest readings are outside the range the models were trained on". It did so for all 26 Sheffield cells by the end, but only for 9 of them when XGBoost first said Critical. For the runaway that both models missed, it showed no such note in the last half hour.

## What to say in the report

- The good Phase 7 results hold for small NCA and NMC cells heated like the NIST ones. They are not proof for other cells or for a car.
- Future work: train on several laboratories and chemistries, use more than one temperature sensor, and add voltage.

## Limits of this test

- All Sheffield cells ran away, so this data says nothing about false alarms on safe cells.
- The driving cell is a single runaway, so it is an example, not a statistic.
- We chose sensor T_3 after seeing that it was the hottest. A real system would not know that in advance.
- "Runaway" is a sudden temperature rise: 10 °C in one second for Sheffield (after the first 2 minutes) and 2 °C for the driving cell, the size we used for NIST. For NIST the event is ignition.

## The files

```
datasets/raw/sheffield/, datasets/raw/clausthal/   originals, never changed
datasets/external/                                 29 upload-ready CSV files and index.csv
evaluation/comparison/external_test.csv            result for every file and model
evaluation/comparison/external_summary.json        the Sheffield summary
```

- The upload-ready files hold the measured values, with our column names. Nothing is filled in. They stop just before runaway.
- Sheffield test `250129-003` is left out, because its cell sensor failed: it reads about 8 °C while the cell burned.
- The driving-cell archives also hold `.pickle` files. **Do not open those.** Such files can run code. Our script reads only the CSV inside.
- In the driving-cell files, voltage and current are empty for some seconds, because they were not measured then.

To make everything again:

```powershell
python data_preparation/build_external_data.py
```

```powershell
python evaluation/external_test.py
```

```powershell
python -m pytest tests/test_external_data.py
```

## Good files for a demonstration

Upload them on the **Data upload** page.

| File in `datasets/external` | Shows |
|---|---|
| `driving_cell_uniform_heating.csv` | Real voltage and current, and a runaway that both models miss |
| `driving_cell_uniform_heating_hottest_sensor.csv` | The same cell with a better placed sensor: both models warn |
| `sheffield_241029-001.csv` | An alarm that comes much too early on another chemistry |

The driving-cell recordings are long, so choose speed 120× for the replay.
