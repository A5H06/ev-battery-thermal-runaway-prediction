"""Checks readings and reads CSV files. Bad data is refused with a clear reason, never repaired."""
import re
from io import BytesIO

import pandas as pd
from pydantic import ValidationError

from backend.config import MAX_READINGS, MIN_READINGS
from backend.schemas.requests import Reading

COLUMNS = list(Reading.model_fields)
UNUSED = {"voltage_v": "voltage", "current_a": "current", "internal_resistance_mohm": "internal resistance"}
# Other headings that are accepted, after simplify().
ALIASES = {
    "temperature_c": {"temperature", "temp", "temp_c", "surface_temp_c", "surface_temperature_c",
                      "surface_temperature", "cell_temperature_c"},
    "time_s": {"time", "seconds", "second", "time_seconds", "elapsed_s"},
    "voltage_v": {"voltage"},
    "current_a": {"current"},
    "internal_resistance_mohm": {"resistance_mohm", "internal_resistance_m"},      # mΩ loses its Ω below
}


class BadReadings(ValueError):
    """The readings cannot be used. The message is shown to the user."""


def check_times(times: list[float | None]) -> None:
    """The models learned from one reading per second, so other spacings are refused."""
    given = [t is not None for t in times]
    if not any(given):
        return
    if not all(given):
        raise BadReadings("Give time_s for every reading, or for none.")
    for i, (before, after) in enumerate(zip(times, times[1:]), start=2):
        if abs(after - before - 1) > 0.1:
            raise BadReadings(f"Readings must be exactly 1 second apart. Reading {i} comes {after - before:g} s "
                              f"after the one before it.")


def simplify(heading) -> str:
    """'Temperature (°C)' becomes 'temperature_c'."""
    return re.sub(r"[^a-z0-9]+", "_", str(heading).lower()).strip("_")


def match_columns(headings: list[str]) -> tuple[dict[str, str], list[str], list[str]]:
    """Returns {file heading: our name}, ignored headings, and problems."""
    found, ignored, problems = {}, [], []
    for heading in headings:
        simple = simplify(heading)
        name = next((c for c in COLUMNS if simple == c or simple in ALIASES[c]), None)
        if name is None and simple.startswith(("time", "date", "elapsed")):
            problems.append(f"The column '{str(heading)[:30]}' looks like a time, but not in seconds. "
                            "Change it to seconds and name it time_s, or remove it.")
        elif name is None:
            ignored.append(str(heading)[:30])
        elif name in found.values():
            problems.append(f"More than one column could be {name}. Keep only one.")
        else:
            found[heading] = name
    if "temperature_c" not in found.values():
        problems.append("No temperature column was found. Name it temperature_c, in °C.")
    return found, ignored, problems


def read_csv(content: bytes) -> dict:
    """Checks an uploaded CSV file. Never raises for a bad file: the reasons are in `problems`."""
    result = {"valid": False, "problems": [], "notes": [], "columns_found": [], "row_count": 0,
              "preview": [], "readings": []}
    try:
        text = content.decode("utf-8-sig").strip("\r\n ")
        separator = max(",;\t", key=text.partition("\n")[0].count)
        # Blank lines are kept as empty rows, because skipping one would hide a missing second.
        table = pd.read_csv(BytesIO(text.encode()), sep=separator, dtype=str, skipinitialspace=True,
                            skip_blank_lines=False)
        if not isinstance(table.index, pd.RangeIndex):
            return {**result, "problems": ["The rows have more values than there are column names."]}
    except pd.errors.ParserError:
        return {**result, "problems": ["Some rows do not fit the column names. Every row needs the same number of values."]}
    except (UnicodeDecodeError, ValueError):      # ValueError covers pandas' empty file error
        return {**result, "problems": ["This is not a readable CSV text file."]}

    found, ignored, problems = match_columns(list(table.columns))
    result["problems"] += problems
    if ignored:
        result["notes"].append(f"Ignored columns: {', '.join(ignored[:10])}.")
    result["row_count"] = len(table)
    if len(table) < MIN_READINGS:
        result["problems"].append(f"At least {MIN_READINGS} rows are needed, one per second. This file has {len(table)}.")
    if len(table) > MAX_READINGS:
        result["problems"].append(f"At most {MAX_READINGS:,} rows are allowed. This file has {len(table):,}.")
    table = table[list(found)].rename(columns=found)
    result["columns_found"] = [c for c in COLUMNS if c in table]
    result["preview"] = table.head(10).astype(object).where(table.head(10).notna(), None).to_dict("records")
    if result["problems"]:
        return result

    required = {"temperature_c", "time_s"}
    numbers = table.apply(pd.to_numeric, errors="coerce")
    for column in table:
        wrong = numbers[column].isna() & (table[column].notna() | (column in required))
        if wrong.any():
            row = int(wrong.idxmax())
            shown = "empty" if pd.isna(table[column][row]) else f"'{str(table[column][row])[:30]}'"
            result["problems"].append(f"{column} must be a number. Row {row + 1} of the data is {shown}.")
    if result["problems"]:
        return result

    readings = numbers.astype(object).where(numbers.notna(), None).to_dict("records")
    for row, reading in enumerate(readings, start=1):
        try:
            Reading(**reading)
        except ValidationError as error:
            first = error.errors()[0]
            result["problems"].append(f"Row {row} of the data: {first['loc'][0]}: {first['msg']}.")
            return result
    try:
        check_times([r.get("time_s") for r in readings])
    except BadReadings as error:
        result["problems"].append(str(error))
        return result
    if "time_s" not in found.values():
        result["notes"].append("There is no time column, so the rows are taken as one second apart.")
    return {**result, "valid": True, "readings": readings}
