import unittest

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


if __name__ == "__main__":
    unittest.main()
