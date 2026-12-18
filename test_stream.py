import unittest
from stream import generate, score, train, evaluate


class ReplayTests(unittest.TestCase):
    def test_labels_excluded(self):
        e = next(generate(1, 1))
        w = [1]*4
        self.assertEqual(score(w, e), score(w, dict(e, fraud=1-e["fraud"])))

    def test_alert_volume(self):
        w = train()
        low, high = [evaluate(w, generate(4, 500), t) for t in (.05, .4)]
        self.assertGreater(low["alerts"], high["alerts"])
        self.assertGreaterEqual(low["recall"], high["recall"])

    def test_budget(self):
        from workload import choose
        rows = [dict(alerts=90,true_alerts=10),dict(alerts=95,true_alerts=12)]
        self.assertEqual(choose(rows,92), rows[0])
        self.assertIsNone(choose(rows,0))

    def test_capacity_and_replay(self):
        from stress import replay
        rows = list(generate(22, 10))
        w = [0]*4
        self.assertEqual(replay(w, rows, cap=2)["reviewed"],2)
        self.assertEqual(replay(w, rows*2)["duplicates"],10)
        with self.assertRaises(ValueError):
            replay(w, rows+[dict(rows[0], amount=-1)])
