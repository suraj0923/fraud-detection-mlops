"""Candidate fraud scorers and the cost-based review policy."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from simulate import FEATURES

REVIEW_COST = 4.0   # assumed cost of one manual review
CAPACITY = 0.03     # at most this share of transactions can be reviewed


def matrix(rows):
    # Column list is explicit, so labels and identifiers can never become inputs.
    return np.array([[r[f] for f in FEATURES] for r in rows], dtype=float)


def labels(rows):
    return np.array([r["fraud"] for r in rows])


class Rules:
    """A hand-written baseline that needs no training."""

    def fit(self, x, y):
        return self

    def predict_proba(self, x):
        f = {name: x[:, i] for i, name in enumerate(FEATURES)}
        points = ((f["amount_ratio"] > 2.5) * f["new_merchant"] + f["foreign"] * f["night"]
                  + (f["recent"] > 5) + (f["account_age_days"] < 90))
        p = np.clip(.01 + .08 * points, 0, 1)
        return np.column_stack([1 - p, p])


CANDIDATES = {
    "rules": Rules,
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "boosting": lambda: HistGradientBoostingClassifier(
        max_iter=80, max_leaf_nodes=8, learning_rate=.05, min_samples_leaf=100,
        early_stopping=False, random_state=0),
}


def priority(model, rows):
    """Expected loss: probability of fraud times the amount at stake."""
    return model.predict_proba(matrix(rows))[:, 1] * matrix(rows)[:, FEATURES.index("amount")]


def outcome(rows, flagged):
    y = labels(rows)
    amounts = np.array([r["amount"] for r in rows])
    alerts, hits = int(flagged.sum()), int(y[flagged].sum())
    missed = float(amounts[(y == 1) & ~flagged].sum())
    return dict(alerts=alerts, true_alerts=hits, precision=round(hits / max(alerts, 1), 4),
                recall=round(hits / max(int(y.sum()), 1), 4),
                cost=round(alerts * REVIEW_COST + missed, 2))


def choose_threshold(model, rows):
    """Cheapest threshold on validation data that stays within review capacity."""
    scores = priority(model, rows)
    limit = int(CAPACITY * len(rows))
    options = np.quantile(scores, np.linspace(1 - CAPACITY, .999, 40))
    valid = [t for t in options if (scores >= t).sum() <= limit] or [float(scores.max()) + 1]
    return float(min(valid, key=lambda t: outcome(rows, scores >= t)["cost"]))


def apply(model, threshold, rows):
    """Score a batch: threshold first, then a hard cap on the queue."""
    scores = priority(model, rows)
    order = np.argsort(-scores, kind="stable")[: int(CAPACITY * len(rows))]
    flagged = np.zeros(len(rows), bool)
    flagged[order] = True
    return outcome(rows, flagged & (scores >= threshold))


def evaluate(model, threshold, rows):
    result = apply(model, threshold, rows)
    result["average_precision"] = round(float(average_precision_score(
        labels(rows), model.predict_proba(matrix(rows))[:, 1])), 4)
    return result
