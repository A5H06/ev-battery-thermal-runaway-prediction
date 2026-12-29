"""Prediction history in a small SQLite file. It stays on this computer."""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from backend import config

DatabaseError = (sqlite3.Error, OSError)
TABLE = """
CREATE TABLE IF NOT EXISTS predictions (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at            TEXT    NOT NULL,
    battery_id            TEXT    NOT NULL,
    source                TEXT    NOT NULL,
    reading_count         INTEGER NOT NULL,
    latest_temperature_c  REAL    NOT NULL,
    overall_alert         TEXT    NOT NULL,
    overall_risk_score    REAL    NOT NULL,
    overall_from_model    TEXT    NOT NULL,
    xgboost_alert         TEXT,
    xgboost_risk_score    REAL,
    lstm_alert            TEXT,
    lstm_risk_score       REAL
)"""


def connect() -> sqlite3.Connection:
    config.DATABASE_FILE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(config.DATABASE_FILE, timeout=5)
    connection.row_factory = sqlite3.Row
    connection.execute(TABLE)
    return connection


def is_available() -> bool:
    try:
        with closing(connect()) as db:
            db.execute("SELECT 1 FROM predictions LIMIT 1")
        return True
    except DatabaseError:
        return False


def save(answer: dict) -> int:
    """Stores one prediction and returns its number."""
    row = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "battery_id": answer["battery_id"], "source": answer["source"], "reading_count": answer["reading_count"],
        "latest_temperature_c": answer["latest"]["temperature_c"], "overall_alert": answer["overall"]["alert"],
        "overall_risk_score": answer["overall"]["risk_score"], "overall_from_model": answer["overall"]["from_model"],
    }
    for name in ("xgboost", "lstm"):
        result = answer["models"].get(name, {})
        row[f"{name}_alert"], row[f"{name}_risk_score"] = result.get("alert"), result.get("risk_score")
    with closing(connect()) as db, db:
        cursor = db.execute(f"INSERT INTO predictions ({', '.join(row)}) VALUES ({', '.join(':' + c for c in row)})", row)
        return cursor.lastrowid


def find(limit: int, offset: int, alert: str | None, alerts_only: bool, source: str | None) -> dict:
    """Newest first."""
    conditions, values = ["1 = 1"], []
    if alert:
        conditions.append("overall_alert = ?")
        values.append(alert)
    if alerts_only:
        conditions.append("overall_alert <> 'Safe'")
    if source:
        conditions.append("source = ?")
        values.append(source)
    where = " AND ".join(conditions)
    with closing(connect()) as db:
        total = db.execute(f"SELECT COUNT(*) FROM predictions WHERE {where}", values).fetchone()[0]
        rows = db.execute(f"SELECT * FROM predictions WHERE {where} ORDER BY id DESC LIMIT ? OFFSET ?",
                          [*values, limit, offset]).fetchall()
    return {"total": total, "items": [dict(r) for r in rows]}
