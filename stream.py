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
        consumer = KafkaConsumer("demo-payments", bootstrap_servers=broker,
                                 auto_offset_reset="earliest", consumer_timeout_ms=15000)
        for message in consumer:
            event = json.loads(message.value)
            probability = score(weights, event)
            print(json.dumps(dict(id=event["id"], score=probability, review=probability >= 0.1)))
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
