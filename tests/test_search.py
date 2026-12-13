import json
from pathlib import Path
import unittest

from search.belief import negative_update, passage_detection
from search.corridor import build


class SearchSmokeTest(unittest.TestCase):
    def test_fixture_has_connected_station_chain_and_valid_zones(self):
        graph = build(use_fixture=True)
        self.assertTrue(graph["synthetic"])
        self.assertEqual(set(graph["nodes"]), {n for zone in graph["zones"].values() for n in zone})
        rail = {(e["from"], e["to"]) for e in graph["edges"] if e["mode"] == "rail"}
        for start, end in zip(graph["stop_order"], graph["stop_order"][1:]):
            self.assertIn((start, end), rail)
            self.assertIn((end, start), rail)

    def test_exact_three_camera_replay(self):
        weights = dict.fromkeys(("a", "b", "c"), 1 / 3)
        weights = negative_update(weights, {"a": 1}, .6, reviewed=True)
        weights = negative_update(weights, {"b": .5}, .4, reviewed=True)
        weights = negative_update(weights, {"c": 1}, .9, reviewed=False)
        for route, expected in zip(("a", "b", "c"), (.4 / 2.2, .8 / 2.2, 1 / 2.2)):
            self.assertAlmostEqual(weights[route], expected)

    def test_infrared_negative_preserves_more_route_probability(self):
        table = json.loads((Path(__file__).resolve().parents[1] / "contracts/pod_table.json").read_text())
        self.assertIsInstance(table["placeholder"], bool)
        weights = {"street": .5, "station": .5}
        outcomes = {}
        for regime in ("day", "infrared"):
            detection = passage_detection(table, regime, 60, 1)
            outcomes[regime] = negative_update(weights, {"street": 1}, detection, reviewed=True)
        if table["placeholder"]:
            self.assertGreater(outcomes["infrared"]["street"], outcomes["day"]["street"])

