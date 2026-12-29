# Phase 1: Dataset research and selection

Status: NIST confirmed as the primary dataset on 2026-12-27. Researched the same day. The NIST spreadsheet has been opened and checked; no other time-series data has been.

How far each fact was checked:

- **[V]** read in the official page, paper, README or file
- **[S]** seen only in a search summary or a partly read page; recheck before citing
- **[?]** not documented in anything that could be read

## 1. Recommendation

| Role | Dataset | Why |
|---|---|---|
| **Primary** | NIST Safe Intervention Windows | 77 experiments, continuous 1 Hz data before the event, defined events (safety-valve breakage and ignition), and tests that did not ignite |
| **Supporting 1** | ORNL/Sandia Mechanically Induced Thermal Runaway | Voltage and temperature over time, 253 files, includes cells named Chevy Volt and Nissan Leaf |
| **Supporting 2** | TU Munich Pulse Resistance and Thermal Runaway Tests | The only candidate documented with voltage, current, resistance and temperature together |
| **Context only** | NASA/NREL Battery Failure Databank | Shows how trigger temperature varies between cells; no time series |
| **Not for training** | NASA Li-ion Battery Aging | No thermal runaway |

**The main compromise:** no dataset found has voltage, current, resistance, temperature, many experiments and event times together. The best dataset for early warning (NIST) records surface temperature only.

## 2. Dataset details

### 2.1 NIST Safe Intervention Windows (primary)

- **Official page:** https://doi.org/10.18434/mds2-4027
- **Data file:** https://data.nist.gov/od/ds/mds2-4027/Li-ion%20Battery%20Safe%20Intervention%20Time%20Temperature%20Data.xlsx (about 0.7 MB; link responds) [V]
- **Paper:** Tam et al., Applied Thermal Engineering, 2026, https://doi.org/10.1016/j.applthermaleng.2026.131107 [V]
- **Background:** NIST Fire Research Division. A heating pad of about 41 W heated single cells until the safety valve broke and the cell ignited. In a second series the heater was switched off at chosen times after valve breakage. [V]
- **Format:** XLSX plus TXT descriptions. [V]
- **Columns (checked in the file):** one sheet. The first column is `Time` (s); the other 77 are `Exp1` to `Exp82`, with excluded test numbers missing. Each holds the surface temperature (°C) of one test. A second header row holds units, and `na` marks missing values. [V]
- **Metadata per test:** experiment number, cell type, state of charge (SOC), heater stop time relative to valve breakage (Appendix A of the paper). [V]
- **Size:** 77 experiments. [V]

| | 18650 NCA, 3.5 Ah | 21700 NMC, 5 Ah |
|---|---|---|
| Continuous heating | 14 | 12 |
| Interrupted heating | 29 | 22 |
| Mean valve breakage to ignition | 228 to 312 s | 66 to 148 s |

- **States covered:** heating before the event, valve breakage, ignition, delayed ignition, and no ignition. There is no ordinary driving or charging data. [V]
- **Licence:** NIST open licence, https://www.nist.gov/open/license. Public access. [V]
- **Suitability:** XGBoost, good. LSTM, usable but small, so the network must be small.
- **Limitations:**
  - No voltage, current or resistance.
  - One surface thermocouple; one trigger (external heating); one heater power; single small cells, not EV packs.
  - The thermocouple failed in Exp 3 and Exp 17, leaving at most 75 usable tests.
  - The outcome of each interrupted test is given by cell colour in the paper's appendix, so it may have to be transcribed.

### 2.2 ORNL/Sandia Mechanically Induced Thermal Runaway (supporting 1)

- **Official page:** https://data.mendeley.com/datasets/sn2kv34r4h (DOI 10.17632/sn2kv34r4h.2) [V]
- **Paper:** Lin et al., Data in Brief 55 (2024) 110609, https://doi.org/10.1016/j.dib.2024.110609 [V]
- **Background:** a slowly moving indenter (1.27 mm/min) presses on a pouch cell until it short-circuits internally. [V]
- **Format:** `main.xlsx` plus 253 raw XLSX files (about 279 MB). Some filenames are marked "copy" or "original", so there are fewer than 253 distinct tests. The paper says "more than 100". [V]
- **Columns:** time, load (lb and N), cell voltage, indenter stroke (in) and displacement (mm), temperature from one or more sensors. `main.xlsx` holds test ID, capacity, SOC, observed severity and calculated severity score (0 to 100). Column positions vary between files. [V]
- **Sampling:** 10 Hz or faster under the protocol. [V]
- **Coverage:** filenames show LCO, LFP, NMC and mixed-cathode cells, 0 to 100% SOC. [V]
- **Event marker:** no runaway timestamp. The protocol detects a short circuit by a voltage drop of 25 mV or more, so a short-circuit time can be derived. [V]
- **Licence:** CC BY 4.0 on the Mendeley page [S]; the article itself is CC BY-NC 4.0 [V].
- **Suitability:** both models, as a separate voltage and temperature experiment.
- **Limitations:** no current or resistance. The failure is forced mechanically, so there may be little or no natural warning beforehand. The severity score is calculated after the test from peak temperature and voltage drop, so it must never be a model input.

### 2.3 TU Munich Isothermal Pulse Resistance and Thermal Runaway Tests (supporting 2)

- **Official page:** https://mediatum.ub.tum.de/1775260 (DOI 10.14459/2025mp1775260)
- **Paper:** Rubio Gómez et al., Journal of Energy Storage 123 (2025) 116640, https://www.sciencedirect.com/science/article/pii/S2352152X25013532 [S]
- **Contents:** voltage, current, calculated pulse resistance (RDC) and temperature for NMC, LFP and sodium-ion cells, plus runaway test videos. [V]
- **Format:** MATLAB files and MKV videos, 67 files, about 4.2 GB. [S]
- **Size:** two experiments on three cell technologies. Number of cells and repeat tests: [?]
- **Exact columns, event times, licence:** [?]. The site blocks automated access, so a person must open the page in a browser.
- **Suitability:** good for showing how resistance changes before runaway. Probably too few tests to train and fairly test a model alone.

### 2.4 NASA/NREL Battery Failure Databank (context only)

- **Official page:** https://www.nlr.gov/transportation/battery-failure [V]
- **Format:** one XLSX, last updated February 2024. [V]
- **Size (counted from the file):** 365 tests, 31 cell descriptions; 156 heater, 110 nail, 99 heater with internal short-circuit device. [V]
- **Columns:** 43, one row per test. They cover test and cell identity, capacity, voltage and mass before the test, trigger mechanism, heat released (total and split by casing, positive and negative ejecta), heater power, time to trigger, average cell temperature at trigger, and masses after the test. [V]
- **Licence:** free to use and copy if the full notice is kept and DOE/NREL/Alliance is credited. [V]
- **Why it cannot train an early-warning model:** each row is a summary written after the event. There is no sequence of measurements before runaway, so there is nothing to predict from. It also has no tests without failure recorded as time series.

### 2.5 NASA Li-ion Battery Aging (not for training)

- **Official page:** https://data.nasa.gov/dataset/li-ion-battery-aging-datasets [V]
- **Download:** the official page holds no file, only a link to a page that timed out. The commonly shared NASA storage link returned "403 Forbidden" when tested. A working official link is still [?].
- **Format:** MATLAB structures. [S] Number of cells: [?]
- **Columns:** cycle type, ambient temperature, start time; measured voltage, current, temperature and time; charger or load voltage and current; capacity; impedance, including electrolyte (Re) and charge-transfer (Rct) resistance. [V]
- **Background:** 18650 cells cycled until capacity faded 30%. [V]
- **Licence:** not specified. [V]
- **Why not:** it contains ageing, not thermal runaway. Mixing it in as the "normal" class would teach the model to recognise the laboratory rather than the danger.

### 2.6 Other datasets checked

| Dataset | Contents | Verdict |
|---|---|---|
| [Warwick internal temperature and pressure](https://data.mendeley.com/datasets/rgfhdhcd9k/2), CC BY 4.0 [V] | 3 cells; voltage, gas pressure, internal and surface temperature; no current | Case study only |
| [OSF multi-modal dataset](https://doi.org/10.17605/OSF.IO/C2HNQ), CC0 [V] | About 8 tests [S]; temperature with pressure or force; no voltage or current | Possible extra temperature test |
| [Valencia overcharge](https://doi.org/10.5281/zenodo.22273467), CC BY 4.0 [V] | 3 overcharge tests; voltage, temperature, electrical profile | Too few tests; good demonstration |
| [Sandia cell abuse and ARC data](https://www.sandia.gov/energystoragesafety/rd-data-repository/) [V] | Self-heating temperature data; README gives no test count or columns | Reserve option |

Found later, on 2026-12-28:

| Dataset | Contents | Use |
|---|---|---|
| [Sheffield constant-power heating](https://doi.org/10.15131/shef.data.29836850), CC BY 4.0 [V] | 27 heated LFP cells; temperature every second; no voltage or current | Used to test the finished models, see `external_datasets.md` |
| [TU Clausthal driving cell](https://zenodo.org/records/13903526), CC BY 4.0 [V] | 2 tests of a 46 Ah cell; temperature, voltage and current | Used to test the finished models, see `external_datasets.md` |
| [Early-warning corpus](https://zenodo.org/records/23181869), CC BY 4.0 [V] | 343 experiments from six public datasets, prepared for early warning | Not used. Good reference and future work |
| [Sheffield oven tests](https://doi.org/10.15131/shef.data.29604494), CC BY 4.0 [V] | 12 oven tests of LFP cells; cell and oven temperature | Not used |

## 3. Comparison

| | NIST | ORNL/Sandia | TU Munich | Failure Databank | NASA Aging |
|---|---|---|---|---|---|
| Temperature over time | Yes | Yes | Yes | No | Yes |
| Voltage over time | No | Yes | Yes | No | Yes |
| Current over time | No | No | Yes | No | Yes |
| Resistance | No | No | Yes | No | Yes |
| Data before the event | Yes | Yes | Likely, unconfirmed | No | No event |
| Event times | Not in the file; ignition recoverable from most curves | Can be derived | Unconfirmed | No | No event |
| Tests without failure | Yes | Unconfirmed | Unconfirmed | No | All |
| Experiments | 77 | More than 100 | Unknown | 365 summaries | Not stated |
| XGBoost early warning | **Good** | Separate experiment | Case study | No | No |
| LSTM early warning | **Usable, small** | Separate experiment | Case study | No | No |

## 4. Proposed prediction target

**Question both models answer:** using only measurements up to now, will this cell ignite within the next H seconds?

The NIST paper treats ignition as thermal runaway, so ignition is the event.

| Label | Definition | Justification |
|---|---|---|
| Critical | Ignition within 60 s | Just under 66 s, the shortest mean gap between valve breakage and ignition |
| Warning | Ignition in 60 to 180 s | Covers the time after valve breakage for most 21700 tests, and part of it for 18650 tests |
| Normal | No ignition within 180 s | Means "no event within the horizon", not "healthy battery" |

- Both models are trained on the main binary target, **ignition within 180 s**. The 60 s limit gives the Critical class.
- These values are provisional. After seeing the data, 60, 120 and 180 s will be compared using training data only.
- The dashboard's 0 to 100 score would be the calibrated probability of ignition within H, times 100.
- Temperature is never used to define a label.

**Rules to keep the result honest**

1. Remove all rows from ignition onwards.
2. If a test ends without ignition, rows in its last H seconds have an unknown label and are left out.
3. Split by experiment, balanced by cell type, SOC and outcome. Rows from one test never appear in two sets.
4. Use the same saved split file for XGBoost and LSTM.
5. **Do not use time since heating began as a feature.** Every test used the same heater power, so elapsed time would act as a clock and give falsely good results.
6. Do not use valve-breakage time, heater stop time or test type as features. A real battery system would not know them.
7. Compare both models with a simple baseline that uses temperature and its rise rate. If they do not beat it, report that.
8. Report results per experiment as well as per row, with confidence intervals.

## 5. Effect on the original plan

| Planned item | With the recommended data |
|---|---|
| Temperature features, dT/dt, moving averages | Fully supported |
| Warning lead time | Supported, if event times can be recovered |
| Voltage features | Only in the separate ORNL/Sandia experiment |
| Current and resistance features | Only if the TU Munich data proves usable |
| Dashboard voltage, current and resistance panels | Can display uploaded values, but must state that the main model does not use them |
| Battery health output | Not supported by the primary dataset |

The datasets will not be merged into one training table. Each has a different failure cause and sensor set, so a model could learn which laboratory a row came from.

**Suggested wording for the guide:** "early warning of thermal runaway in lithium-ion cells under external heating, as a research prototype for EV batteries". The data does not support claiming validated prediction for real EV packs.

## 6. First checks in Phase 2

Status after inspecting the NIST file (its checksum matches the one NIST publishes):

1. **Event times: not in the file.** Ignition shows as a sudden temperature jump in most tests, so it can be recovered from the curves and checked against Table 2 of the paper. Valve breakage is harder to see and is not used. Outcomes were taken from the appendix colours. Some "no ignition" curves show a much later burn, which appears to be deliberate reheating; see `phase2_nist_dataset.md`.
2. **Interrupted tests: complete.** They start near room temperature and cover the whole heating period.
3. **Usable tests: 75 of 77.** Exp 3 and Exp 17 are empty. The other 75 have 1 Hz data with no gaps.
4. TU Munich licence, number of tests and columns: still open.

## 7. Policy on made-up and simulated data

- Voltage, current or resistance values will not be invented and added to the NIST tests. A model trained on them would only learn the formula used to invent them.
- Features calculated from real measurements (such as dT/dt) and cell details from the paper (cell type, capacity, SOC) are allowed.
- Simulated data is allowed only if it is generated by a documented model, marked `synthetic` in the file and dashboard, and kept out of the test set and headline results.
