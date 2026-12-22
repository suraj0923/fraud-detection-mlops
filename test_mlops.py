import json
import tempfile
import unittest

import drift
import models
import registry
import simulate
import train
from stream import handle


class SimulationTests(unittest.TestCase):
    def test_labels_and_ids_never_reach_the_model(self):
        rows = simulate.month(1, 50)
        changed = [dict(r, fraud=1 - r["fraud"], id="x") for r in rows]
        self.assertTrue((models.matrix(rows) == models.matrix(changed)).all())

    def test_labels_arrive_late(self):
        self.assertEqual(simulate.known_months(5, range(1, 13)), [1, 2, 3])

    def test_drift_is_detected_only_after_the_change(self):
        base = drift.baseline(simulate.month(1, 4000))
        calm = drift.psi(base, simulate.month(2, 4000))
        moved = drift.psi(base, [dict(r, recent=r["recent"] + 8) for r in simulate.month(2, 4000)])
        self.assertLess(max(calm.values()), drift.PSI_LIMIT)
        self.assertGreater(moved["recent"], drift.PSI_LIMIT)


class PolicyTests(unittest.TestCase):
    def test_review_queue_never_exceeds_capacity(self):
        rows = simulate.month(1, 1000)
        result = models.apply(models.Rules(), 0.0, rows)
        self.assertLessEqual(result["alerts"], int(models.CAPACITY * 1000))

    def test_gate(self):
        champion = dict(cost=100, recall=.5)
        self.assertTrue(registry.passes_gate(dict(cost=90, recall=.5), champion))
        self.assertFalse(registry.passes_gate(dict(cost=99.5, recall=.6), champion))
        self.assertFalse(registry.passes_gate(dict(cost=50, recall=.4), champion))

    def test_registry_rollback_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = registry.Registry(tmp)
            for name in ("one", "two"):
                reg.promote(reg.register(dict(name=name), {}))
            self.assertEqual(reg.champion()["name"], "two")
            reg.rollback()
            self.assertEqual(registry.Registry(tmp).champion()["name"], "one")
            with self.assertRaises(ValueError):
                reg.rollback()

    def test_lifecycle_uses_only_past_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = train.lifecycle(tmp, per_month=1500, log=lambda *_: None)
            for v in registry.Registry(tmp).state["versions"]:
                self.assertLess(max(v["trained_on"]), v["validated_on"])
            first_live = {m["champion"]: m["month"] for m in reversed(report["months"])}
            for v in registry.Registry(tmp).state["versions"]:
                if v["version"] in first_live:
                    self.assertLessEqual(v["validated_on"],
                                         first_live[v["version"]] - 1 - simulate.LABEL_DELAY)


class ConsumerTests(unittest.TestCase):
    def test_bad_and_repeated_messages(self):
        good = dict(id="a", amount=10, foreign=0, recent=1)
        seen, weights = {}, [0, 0, 0, 0]
        kinds = [handle(m, weights, seen)[0] for m in (
            json.dumps(good), json.dumps(good), json.dumps(dict(good, amount=11)),
            b"not json", json.dumps({"id": "b"}), json.dumps(dict(good, id="c", amount="9")),
            json.dumps([1]))]
        self.assertEqual(kinds, ["scored", "duplicate"] + ["rejected"] * 5)
