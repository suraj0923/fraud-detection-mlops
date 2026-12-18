"""Compare a fixed threshold with a hard per-batch review cap."""
import json
from stream import generate, score, train


def replay(weights, events, threshold=.19, cap=500):
    unique = {}
    duplicates = 0
    for event in events:
        key = event["id"]
        if key in unique:
            if event != unique[key]:
                raise ValueError("Conflicting replay")
            duplicates += 1
        else:
            unique[key] = event
    ranked = sorted(((score(weights,e),key) for key,e in unique.items()),
                    key=lambda x:(-x[0],x[1]))
    eligible = [k for p,k in ranked if p >= threshold]
    selected = eligible[:cap]
    return dict(events=len(unique), duplicates=duplicates, eligible=len(eligible),
                reviewed=len(selected), deferred=len(eligible)-len(selected),
                detected=sum(unique[k]["fraud"] for k in selected),
                deferred_positive=sum(unique[k]["fraud"] for k in eligible[cap:]))


if __name__ == "__main__":
    weights = train()
    batch = list(generate(25,10000))
    surge = batch + list(generate(77,5000))
    print(json.dumps({"normal":replay(weights,batch),
                      "surge":replay(weights,surge+surge[:500])},indent=2))
