import sqlite3
import tempfile
import unittest
from pathlib import Path

from app.store import Store


class StoreHistory(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")

    def test_latest_world_is_the_last_saved_tick(self):
        self.store.save_tick({"tick": 1, "x": "a"}, [], {"tick": 1})
        self.store.save_tick({"tick": 2, "x": "b"}, [], {"tick": 2})
        self.assertEqual(self.store.latest_world(), {"tick": 2, "x": "b"})

    def test_events_page_back_from_newest(self):
        for tick in range(1, 6):
            self.store.save_tick({"tick": tick}, [{"tick": tick, "kind": "k", "citizen": None, "text": str(tick)}],
                                 {"tick": tick})
        newest = self.store.events(limit=2)
        older = self.store.events(before_id=newest[-1]["id"], limit=2)
        self.assertEqual([e["text"] for e in newest + older], ["5", "4", "3", "2"])

    def test_exams_are_the_newest_samples_in_tick_order(self):
        for tick in (2, 1, 3):
            self.store.save_tick({"tick": tick}, [], {"tick": tick}, {"tick": tick, "score": tick})
        self.store.save_tick({"tick": 4}, [], {"tick": 4})
        self.assertEqual([e["tick"] for e in self.store.exams(2)], [2, 3])
        self.assertEqual([e["tick"] for e in self.store.exams(10)], [1, 2, 3])

    def test_first_exam_is_the_oldest_sample(self):
        self.assertIsNone(self.store.first_exam())
        for tick in (2, 1, 3):
            self.store.save_tick({"tick": tick}, [], {"tick": tick}, {"tick": tick, "score": tick})
        self.assertEqual(self.store.first_exam()["tick"], 1)


class DatabaseVersion(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "potatobrain.sqlite3"

    def tearDown(self):
        self.tmp.cleanup()

    def make_database(self, version=None, data=False,
                      schema=("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
                              "CREATE TABLE states (tick INTEGER PRIMARY KEY, world TEXT NOT NULL);")):
        db = sqlite3.connect(str(self.path))
        db.executescript(schema)
        if version is not None:
            db.execute("INSERT INTO meta VALUES ('world_version', ?)", (version,))
        if data:
            db.execute("INSERT INTO states VALUES (1, '{}')")
        db.commit()
        db.close()

    def test_another_variant_is_renamed_and_a_new_world_starts(self):
        self.make_database("zupa-1", data=True)
        store = Store(str(self.path))
        self.assertEqual(store.get_meta("world_version"), "osada-2")
        self.assertIsNone(store.latest_world())
        self.assertTrue(Path(str(self.path) + ".zupa-1.bak").is_file())

    def test_unversioned_data_is_renamed_to_old(self):
        self.make_database(data=True)
        Store(str(self.path))
        self.assertTrue(Path(str(self.path) + ".old.bak").is_file())

    def test_database_without_the_osada_tables_starts_without_error(self):
        self.make_database(schema="CREATE TABLE something (x TEXT);")
        store = Store(str(self.path))
        self.assertEqual(store.get_meta("world_version"), "osada-2")
        self.assertIsNone(store.latest_world())

    def test_empty_database_is_adopted_in_place(self):
        self.make_database(schema="CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
        Store(str(self.path))
        self.assertFalse(Path(str(self.path) + ".old.bak").exists())


if __name__ == "__main__":
    unittest.main()
