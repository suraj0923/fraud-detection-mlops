# Payment review simulator

[Interactive results](https://suraj0923.github.io/fraud-detection-mlops/) · [Dashboard source](docs/index.html)

```mermaid
flowchart TD
    Generator --> Events --> Scoring --> Alerts --> Evaluation
```

How much fraud can a review team catch as its alert budget changes?

    python3 stream.py

The offline demo trains logistic regression with stochastic gradient updates on 30,000 synthetic transactions. It replays the same 10,000 new events at four thresholds and reports precision, recall and alert volume. The synthetic generator uses a logistic relationship by design. Real payment performance cannot be inferred from these scores.

## Kafka adapter

Install requirements.txt and set KAFKA_BOOTSTRAP to an existing local test broker. Create the demo-payments topic, run python3 stream.py produce and then python3 stream.py consume. The producer omits outcome labels. The consumer scores events immediately and exits after 15 seconds of inactivity. It replays from the beginning on restart. Use a fresh topic for a clean demonstration.

The model uses amount, a foreign transaction flag and a simulated prior transaction count. The 0.10 review threshold illustrates a workload choice. The demo never authorizes or blocks payments. No real financial records are used.

## Verification and container

Run `python3 -m unittest` in the project environment. Build the aggregate dashboard with `docker build -t portfolio-demo .` and start it with `docker run --rm -p 127.0.0.1:8080:8080 portfolio-demo`. Open http://localhost:8080. The image serves a browser application and aggregate snapshots. Regenerating analysis files does not automatically refresh the embedded data.

For a disposable local broker, run docker compose up -d, set KAFKA_BOOTSTRAP=localhost:9092 in the environment and wait for the broker to start. The standalone broker defaults support automatic topic creation. Stop it with docker compose down.

## Threshold selection under a staffing constraint

Run `python workload.py`. For each budget, maximize simulated true alerts on a separate validation stream (seed 31) over 100 thresholds, breaking ties in favor of fewer alerts. At a 500-review target, a 0.19 threshold yields 487 alerts on the original test replay, 177 confirmed synthetic events and 310 false positives. A threshold cannot enforce a hard capacity limit. A real queue would also require prioritization and monitoring.

## Stress test a hard review cap

Run `python stress.py` to compare a normal batch with 50% more unique events and 500 duplicate deliveries. Exact retries collapse by event ID. Conflicts stop the run. Rank eligible events by score with a deterministic ID tie-break and retain at most 500. Labels are used only for retrospective evaluation. [Inspect deferred positives](stress.json). This in-memory batch policy requires a complete window and is separate from the immediate Kafka consumer.
