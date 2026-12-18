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
