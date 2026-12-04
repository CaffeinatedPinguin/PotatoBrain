"""SQLite history: the world after every tick, the chronicle and the learning metrics."""

import json
import sqlite3
import threading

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
"""


class Store:
    def __init__(self, path):
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.db.commit()

    def get_meta(self, key):
        with self.lock:
            row = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key, value):
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(value)))

    def save_tick(self, world, events, metrics):
        """Store one tick atomically; returns the events with their ids."""
        saved = []
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO states (tick, world) VALUES (?, ?)",
                            (world["tick"], json.dumps(world)))
            self.db.execute("INSERT OR REPLACE INTO metrics (tick, data) VALUES (?, ?)",
                            (metrics["tick"], json.dumps(metrics)))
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
