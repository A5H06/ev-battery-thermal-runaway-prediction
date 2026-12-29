"""Turns second-by-second model status into a steady alert."""
import pandas as pd

from backend.config import CLEAR_AFTER_S

LEVELS = ["Safe", "Warning", "Critical"]
MESSAGES = {
    "Safe": "The model sees a low risk of ignition within 3 minutes.",
    "Warning": "The model sees a raised risk of ignition within 3 minutes.",
    "Critical": "The model sees a raised risk of ignition within 1 minute.",
}


def explain(status: str, alert: str) -> str:
    """One sentence for the dashboard. `status` is the latest second, `alert` is the steady level."""
    if status == alert:
        return MESSAGES[alert]
    return (f"The latest reading is {status}, but the {alert} alert stays on until the risk has been lower "
            f"for {CLEAR_AFTER_S} seconds.")


def hold_alerts(status: pd.Series, clear_after: int = CLEAR_AFTER_S) -> pd.Series:
    """The highest level seen in the last `clear_after` seconds.

    An alert goes up at once, but comes down only when the model has stayed at a lower
    level for that long. This stops it from flickering. It never hides or delays an alert.
    """
    numbers = status.map({level: i for i, level in enumerate(LEVELS)}).astype(float)
    held = numbers.rolling(clear_after, min_periods=1).max().where(numbers.notna())
    return held.map(dict(enumerate(LEVELS))).astype(object).where(held.notna(), None)


def alert_changes(alerts: pd.Series) -> list[dict]:
    """Each moment the alert level changed. The first entry is the starting level."""
    ready = alerts[alerts.notna()]
    changed = ready[ready != ready.shift()]
    return [{"second": int(second), "level": level} for second, level in changed.items()]
