"""Fictional card transactions by month, with drift and delayed labels."""
import math
import random

FEATURES = ["amount", "amount_ratio", "foreign", "night", "new_merchant", "recent", "account_age_days"]
DRIFT_MONTH = 8
LABEL_DELAY = 1  # a month's labels are known only after one further full month


def month(number, n=5000, seed=11, drift_month=DRIFT_MONTH):
    """Transactions for one month. After drift_month a new small-amount pattern appears."""
    rng = random.Random(seed * 1000 + number)
    customers = random.Random(seed)
    base = [20 + customers.expovariate(1 / 60) for _ in range(800)]
    age = [customers.randrange(10, 3000) for _ in range(800)]
    rows = []
    for i in range(n):
        c = rng.randrange(800)
        foreign, night = int(rng.random() < .12), int(rng.random() < .18)
        new_merchant = int(rng.random() < .25)
        recent = min(int(rng.expovariate(.6)), 15)
        ratio = math.exp(rng.gauss(0, .8))
        # Mostly interactions, so a single straight-line score cannot capture everything.
        risk = (-6.5 + 4.5 * (ratio > 2.5) * new_merchant + 4.0 * foreign * night
                + .5 * max(recent - 4, 0) + 1.5 * (age[c] < 90) + .7 * foreign)
        # New pattern: account takeover, large domestic night purchases on established accounts.
        if number >= drift_month and rng.random() < .03:
            ratio, new_merchant, night, foreign = rng.uniform(2.0, 4.0), 1, 1, 0
            risk = .4
        amount = base[c] * ratio
        rows.append(dict(id=f"{number}-{i}", month=number, amount=round(amount, 2),
                         amount_ratio=round(ratio, 4), foreign=foreign, night=night,
                         new_merchant=new_merchant, recent=recent, account_age_days=age[c],
                         fraud=int(rng.random() < 1 / (1 + math.exp(-risk)))))
    return rows


def known_months(now, available):
    """Months whose labels have arrived by the start of month `now`."""
    return [m for m in available if m < now - LABEL_DELAY]
