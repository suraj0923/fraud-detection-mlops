"""Validate review budgets on a separate synthetic stream."""
import json
from stream import generate, train, evaluate


def choose(rows, budget):
    eligible = [r for r in rows if r["alerts"] <= budget]
    return max(eligible, key=lambda r: (r["true_alerts"], -r["alerts"]), default=None)


if __name__ == "__main__":
    model = train()
    trials = [dict(threshold=i/100, **evaluate(model, generate(31, 10000), i/100)) for i in range(1, 101)]
    results = []
    for budget in (100,250,500,1000,2000):
        selection = choose(trials, budget)
        threshold = selection["threshold"]
        results.append(dict(budget=budget, threshold=threshold, validation_alerts=selection["alerts"],
                            **evaluate(model, generate(25, 10000), threshold)))
    print(json.dumps(results, indent=2))
