# Phase 2: NIST early-warning dataset

Built from real NIST measurements. No value is simulated or filled in.

## How to rebuild it

```powershell
pip install -r requirements.txt
python data_preparation/build_nist_dataset.py
python data_preparation/plot_nist_dataset.py
python data_preparation/make_split.py
python data_preparation/build_features.py
```

The last two create the shared split and the feature table used in Phases 3 to 5. After training the model (see `phase5_xgboost.md`), run every check with `python -m pytest tests`.

## Files

| File | Contents |
|---|---|
| `datasets/raw/nist/` | Original NIST spreadsheet, never changed |
| `data_preparation/nist_experiment_metadata.csv` | Cell type, SOC, heater stop time and outcome of each test, copied from Appendix A of the paper |
| `datasets/cleaned/nist_experiments.csv` | One row per test, with event times (77 rows, 75 usable) |
| `datasets/cleaned/nist_timeseries_clean.csv` | Every reading with proper column names (79,011 rows) |
| `datasets/processed/nist_early_warning.csv` | Readings before the event, with features and labels (52,296 rows) |

## Columns in `nist_early_warning.csv`

| Column | Meaning | Source | Model input? |
|---|---|---|---|
| `experiment_id` | NIST test number | NIST | No, used for splitting |
| `cell_type` | 18650 or 21700 | Paper | Allowed, see limitations |
| `cathode` | NCA or NMC | Paper | Allowed, same information as `cell_type` |
| `capacity_ah` | Rated capacity (Ah) | Paper | Allowed, same information as `cell_type` |
| `soc_percent` | Charge level at the start (%) | Paper | Allowed, see limitations |
| `time_s` | Seconds since the recording began | NIST | **No**, it acts as a clock |
| `surface_temp_c` | Surface temperature (°C) | NIST | Yes |
| `initial_temp_c` | First reading, close to room temperature | Calculated | Yes |
| `temp_rise_c` | Rise since the first reading | Calculated | Yes |
| `dT_dt_10s`, `dT_dt_30s` | Average heating rate over the last 10 s and 30 s (°C/s) | Calculated | Yes |
| `dT_dt_change_30s` | How much the heating rate changed in 30 s | Calculated | Yes |
| `temp_mean_30s`, `temp_std_30s` | Moving average and spread over the last 30 s | Calculated | Yes |
| `time_to_ignition_s` | Seconds until ignition; blank if the cell never ignited | Label | **No**, it is the answer |
| `ignition_within_180s` | 1 if ignition follows within 180 s, otherwise 0 | Label | Target |
| `risk_level` | normal, warning (60 to 180 s) or critical (60 s or less) | Label | Target |

Every feature uses the current and earlier readings only. A test confirms this.

## Rules used to build it

1. **Ignition time** is the first second where temperature jumps up or down by 2 °C or more. Downward jumps count because some cells were thrown off the sensor. Group averages agree with Table 2 of the paper within 10 s.
2. **Outcome** (ignited or not) comes from the paper's appendix colours, not from our own judgement.
3. **Later burns are removed.** Twelve "no ignition" cells cooled, then heated up again and most of them burned. The new heating rate is close to the original one, so the heater was almost certainly switched back on to dispose of the cell. The paper does not state this for these tests; it is our reading of the curves. Everything from 10 s before reheating is left out.
4. **Unknown labels are left out.** For cells that did not ignite, the last 180 s before the record stops are dropped, because what followed was not observed.
5. **First 40 s are dropped,** because the features need that much history.

## Result

| | Tests | Readings |
|---|---|---|
| Ignited | 56 | 36,301 |
| Did not ignite | 19 | 15,995 |
| **Total** | **75** | **52,296** |

| Risk level | Readings | Share |
|---|---|---|
| Normal | 42,216 | 80.7% |
| Warning | 6,720 | 12.8% |
| Critical | 3,360 | 6.4% |

![All tests](figures/nist_all_tests.png)
![Reheating example](figures/nist_reheating_example.png)

## Limitations

- **There are 75 independent examples, not 52,296.** Readings from one test are nearly copies of each other. Always split by `experiment_id`.
- **Every 21700 cell at 75% or 100% SOC ignited.** A model could learn "21700 and highly charged means ignition". Train with and without `cell_type` and `soc_percent` and compare.
- **All cells were heated the same way,** so the curves are very similar until the heater stops. Results will not carry over directly to other causes of failure.
- **Exp 2 and Exp 12 ignited about 80 s later than their repeats.** They are kept, but the paper's averages appear to leave them out.
- **Exp 44 is inconsistent in the paper.** It is marked as delayed ignition at 193 s, while Table 3 gives 193 s as a safe time. Its curve shows ignition, so it is labelled as ignited.
- Exp 3 and Exp 17 have no temperature data.
- Voltage, current and resistance were not measured.
