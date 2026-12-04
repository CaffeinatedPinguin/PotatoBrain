"""SQLite history: the world after every tick, the chronicle, metrics and exam samples."""

import json
import os
import sqlite3
import threading
from pathlib import Path

WORLD_VERSION = "osada-2"
HISTORY_TABLES = ("states", "events", "metrics", "exams")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS states (tick INTEGER PRIMARY KEY, world TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tick INTEGER NOT NULL,
    kind TEXT NOT NULL,
    citizen INTEGER,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS metrics (tick INTEGER PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS exams (tick INTEGER PRIMARY KEY, data TEXT NOT NULL);
"""


def read_version(db):
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    version = None
    if "meta" in tables:
        row = db.execute("SELECT value FROM meta WHERE key = 'world_version'").fetchone()
        version = row[0] if row else None
    has_data = False
    for table in HISTORY_TABLES:
        if table in tables and db.execute("SELECT 1 FROM " + table + " LIMIT 1").fetchone():
            has_data = True
    return version, has_data


def backup_foreign_database(path):
    """Rename a database from another variant (or unversioned with data) to <name>.<v>.bak."""
    path = Path(path)
    if not path.is_file():
        return
    try:
        db = sqlite3.connect(str(path))
        try:
            version, has_data = read_version(db)
        finally:
            db.close()
    except sqlite3.DatabaseError:  # not a database we can read: keep it, start fresh
        version, has_data = "old", True
    if version == WORLD_VERSION or (version is None and not has_data):
        return
    suffix = "".join(ch for ch in str(version or "old") if ch.isalnum() or ch in "-_.")[:40] or "old"
    os.replace(str(path), str(path.with_name(path.name + "." + suffix + ".bak")))


class Store:
    def __init__(self, path):
        self.lock = threading.Lock()
        if path != ":memory:":
            backup_foreign_database(path)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.db.commit()
        self.set_meta("world_version", WORLD_VERSION)

    def get_meta(self, key):
        with self.lock:
            row = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key, value):
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(value)))

    def save_tick(self, world, events, metrics, exam=None):
        """Store one tick atomically; returns the events with their ids."""
        saved = []
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO states (tick, world) VALUES (?, ?)",
                            (world["tick"], json.dumps(world)))
            self.db.execute("INSERT OR REPLACE INTO metrics (tick, data) VALUES (?, ?)",
                            (metrics["tick"], json.dumps(metrics)))
            if exam is not None:
                self.db.execute("INSERT OR REPLACE INTO exams (tick, data) VALUES (?, ?)",
                                (exam["tick"], json.dumps(exam)))
            for event in events:
                cursor = self.db.execute(
                    "INSERT INTO events (tick, kind, citizen, data) VALUES (?, ?, ?, ?)",
                    (event["tick"], event["kind"], event["citizen"], json.dumps(event)))
                saved.append(dict(event, id=cursor.lastrowid))
        return saved

    def latest_world(self):
        with self.lock:
            row = self.db.execute("SELECT world FROM states ORDER BY tick DESC LIMIT 1").fetchone()
        return json.loads(row[0]) if row else None

    def events(self, before_id=None, limit=50):
        """Newest first; pass the smallest id you have as before_id to page back."""
        query = "SELECT id, data FROM events"
        args = []
        if before_id is not None:
            query += " WHERE id < ?"
            args.append(before_id)
        query += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self.lock:
            rows = self.db.execute(query, args).fetchall()
        return [dict(json.loads(data), id=row_id) for row_id, data in rows]

    def metrics(self, since_tick=0, limit=5000):
        """Oldest first, ticks after since_tick."""
        with self.lock:
            rows = self.db.execute(
                "SELECT data FROM metrics WHERE tick > ? ORDER BY tick LIMIT ?", (since_tick, limit)
            ).fetchall()
        return [json.loads(data) for (data,) in rows]

    def exams(self, limit=2000):
        """Newest limit samples, oldest first."""
        with self.lock:
            rows = self.db.execute(
                "SELECT data FROM exams ORDER BY tick DESC LIMIT ?", (limit,)
            ).fetchall()
        return [json.loads(data) for (data,) in reversed(rows)]

    def first_exam(self):
        """The oldest stored sample, or None before the first exam."""
        with self.lock:
            row = self.db.execute("SELECT data FROM exams ORDER BY tick ASC LIMIT 1").fetchone()
        return json.loads(row[0]) if row else None
