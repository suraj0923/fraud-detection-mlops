"""Synthetic card event replay and optional Kafka scoring."""
import json
import math
import random
import sys


def generate(seed, n):
    rng = random.Random(seed)
    for i in range(n):
        amount = round(rng.expovariate(1/80), 2)
        foreign = int(rng.random() < 0.15)
        recent = rng.randrange(6)
        risk = -6 + amount / 90 + 1.5 * foreign + 0.45 * recent
        yield dict(id=f"{seed}-{i}", amount=amount, foreign=foreign, recent=recent,
                   fraud=int(rng.random() < 1/(1+math.exp(-risk))))


def features(event):
    return [1, event["amount"]/100, event["foreign"], event["recent"]/5]


def score(weights, event):
    z = sum(w*x for w, x in zip(weights, features(event)))
    return 1/(1+math.exp(-max(-60, min(60, z))))


def train():
    weights = [0.0]*4
    for event in generate(17, 30000):
        error = event["fraud"] - score(weights, event)
        weights = [w+0.025*error*x for w, x in zip(weights, features(event))]
    return weights


def evaluate(weights, events, threshold):
    hits = alerts = positives = 0
    for event in events:
        flag = score(weights, event) >= threshold
        alerts += flag
        positives += event["fraud"]
        hits += flag * event["fraud"]
    return dict(alerts=alerts, positives=positives, true_alerts=hits,
                precision=round(hits/max(alerts, 1), 4), recall=round(hits/max(positives, 1), 4))


def handle(raw, weights, seen):
    """Classify one message as scored, duplicate or rejected. Never raises on bad input."""
    try:
        event = json.loads(raw)
        key = event["id"]
        values = (event["amount"], event["foreign"], event["recent"])
        if (not isinstance(key, str) or not key
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values)
                or not 0 <= values[0] < 1e9 or values[1] not in (0, 1) or not 0 <= values[2] <= 1000):
            raise ValueError("invalid field")
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        return "rejected", f"rejected message: {type(error).__name__}"
    if key in seen:
        if seen[key] == values:
            return "duplicate", None
        return "rejected", "rejected message: conflicting replay"
    seen[key] = values
    probability = score(weights, event)
    return "scored", dict(id=key, score=probability, review=probability >= 0.1)


def kafka(mode, weights):
    from kafka import KafkaConsumer, KafkaProducer
    import os
    broker = os.environ["KAFKA_BOOTSTRAP"]
    if mode == "produce":
        producer = KafkaProducer(bootstrap_servers=broker)
        for event in generate(33, 100):
            event.pop("fraud")
            producer.send("demo-payments", json.dumps(event).encode()).get(timeout=10)
        producer.close()
    elif mode == "consume":
        consumer = KafkaConsumer("demo-payments", bootstrap_servers=broker, group_id="demo-review",
                                 auto_offset_reset="earliest", enable_auto_commit=False,
                                 consumer_timeout_ms=30000)
        dead = KafkaProducer(bootstrap_servers=broker)
        seen = {}
        for message in consumer:
            kind, result = handle(message.value, weights, seen)
            if kind == "scored":
                print(json.dumps(result), flush=True)
            elif kind == "rejected":
                dead.send("demo-payments-dlq", message.value or b"").get(timeout=10)
                print(result, file=sys.stderr)
            consumer.commit()  # after the work, so a crash repeats a message rather than losing it
        dead.close()
        consumer.close()
    else:
        raise ValueError("Choose produce or consume")


if __name__ == "__main__":
    model = train()
    if len(sys.argv) > 1:
        kafka(sys.argv[1], model)
    else:
        print(json.dumps({t: evaluate(model, generate(25, 10000), t)
                          for t in [0.05, 0.1, 0.2, 0.4]}, indent=2))
