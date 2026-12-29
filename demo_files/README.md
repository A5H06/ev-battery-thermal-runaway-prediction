# Demo files

Five CSV files for the presentation.

1. Start the project with `python run.py`.
2. Open **Data upload**, press **Choose a file** and pick one.
3. Press **Run prediction**. The Dashboard opens at the **end** of the recording.
4. Press **Replay** to watch it from the start.

## What each file shows

Times are seconds from the start of the recording.

| File | Data | What you should see |
|---|---|---|
| `4_simulated_normal_drive.csv` | Simulated | Safe all the way, 25 to 33 °C. Voltage, current and resistance are filled in |
| `1_lab_cell_ignited.csv` | Real lab test | Safe, then Warning (XGBoost at 486, LSTM at 511), then Critical (626 and 618). The cell ignited at 706 |
| `2_lab_cell_did_not_ignite.csv` | Real lab test | Warning from about 580 to 630, then Safe again. The heater was switched off and the cell cooled down |
| `3_lab_models_disagree.csv` | Real lab test | From 699 to 798, XGBoost says Safe and the LSTM says Critical. The cell ignited at 963, after both had said Critical |
| `5_bad_file_empty_value.csv` | File 1 with one value removed | Refused: "Row 100 of the data is empty" |

The rows above are in a good order for a presentation: normal, dangerous, saved, disagreement, bad file.

## What to say about them

- **File 1:** XGBoost warned 220 seconds before ignition and the LSTM 195 seconds before.
- **File 2:** an alert does not mean that ignition is certain. This cell became dangerous and was saved.
- **File 3:** this is why the project shows both models. To see it, drag the slider to about 750.
- **File 4:** the page adds two notes. The models use temperature only, and they learned from heated lab cells, so a calm cell is outside what they were trained on. "Safe" here is not proof that they work in a real car.
- **File 5:** bad data is refused, never repaired or guessed.

## Where the data comes from

- Files 1, 2 and 3 are NIST experiments 53, 25 and 59, unchanged ([doi 10.18434/mds2-4027](https://doi.org/10.18434/mds2-4027)). They are from the test set, so the final models were not trained on them. Recordings stop just before ignition.
- File 4 is invented. It is only for showing the screen and was never used for training or results. **Say so when you show it.**

To make the files again:

```powershell
python data_preparation/make_demo_files.py
```
