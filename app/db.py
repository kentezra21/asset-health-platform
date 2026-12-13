"""SQLite storage for readings, predictions, and alerts."""
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "platform.db"
_lock = threading.Lock()


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _connect() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS readings (
            asset_id TEXT NOT NULL,
            cycle INTEGER NOT NULL,
            data TEXT NOT NULL,
            ts TEXT NOT NULL,
            PRIMARY KEY (asset_id, cycle)
        );
        CREATE TABLE IF NOT EXISTS predictions (
            asset_id TEXT NOT NULL,
            cycle INTEGER NOT NULL,
            rul REAL NOT NULL,
            status TEXT NOT NULL,
            recommendation TEXT NOT NULL,
            ts TEXT NOT NULL,
            PRIMARY KEY (asset_id, cycle)
        );
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            asset_id TEXT NOT NULL,
            cycle INTEGER NOT NULL,
            level TEXT NOT NULL,
            message TEXT NOT NULL,
            ts TEXT NOT NULL
        );
        """)


def _now():
    return datetime.now(timezone.utc).isoformat()


def insert_reading(asset_id, cycle, data: dict):
    with _lock, _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO readings VALUES (?, ?, ?, ?)",
            (asset_id, cycle, json.dumps(data), _now()))


def insert_prediction(asset_id, cycle, rul, status, recommendation: dict):
    with _lock, _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO predictions VALUES (?, ?, ?, ?, ?, ?)",
            (asset_id, cycle, rul, status, json.dumps(recommendation), _now()))


def insert_alert(asset_id, cycle, level, message):
    with _lock, _connect() as conn:
        conn.execute(
            "INSERT INTO alerts (asset_id, cycle, level, message, ts) VALUES (?, ?, ?, ?, ?)",
            (asset_id, cycle, level, message, _now()))


def get_history(asset_id, limit=200):
    """Readings for one asset, oldest first, as list of dicts."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT cycle, data FROM readings WHERE asset_id = ? "
            "ORDER BY cycle DESC LIMIT ?", (asset_id, limit)).fetchall()
    out = []
    for r in reversed(rows):
        d = json.loads(r["data"])
        d["cycle"] = r["cycle"]
        out.append(d)
    return out


def get_latest_predictions():
    """Most recent prediction per asset."""
    with _connect() as conn:
        rows = conn.execute("""
            SELECT p.* FROM predictions p
            JOIN (SELECT asset_id, MAX(cycle) mc FROM predictions GROUP BY asset_id) m
              ON p.asset_id = m.asset_id AND p.cycle = m.mc
            ORDER BY p.rul ASC""").fetchall()
    return [dict(r, recommendation=json.loads(r["recommendation"])) for r in rows]


def get_prediction_history(asset_id, limit=200):
    with _connect() as conn:
        rows = conn.execute(
            "SELECT cycle, rul, status FROM predictions WHERE asset_id = ? "
            "ORDER BY cycle DESC LIMIT ?", (asset_id, limit)).fetchall()
    return [dict(r) for r in reversed(rows)]


def get_last_status(asset_id):
    with _connect() as conn:
        row = conn.execute(
            "SELECT status FROM predictions WHERE asset_id = ? "
            "ORDER BY cycle DESC LIMIT 1", (asset_id,)).fetchone()
    return row["status"] if row else None


def get_alerts(limit=50):
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def reset():
    """Clear all data (used when restarting the simulation)."""
    with _lock, _connect() as conn:
        conn.executescript(
            "DELETE FROM readings; DELETE FROM predictions; DELETE FROM alerts;")
