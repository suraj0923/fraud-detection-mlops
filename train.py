"""Simulate a year of operation: train, monitor, retrain, gate and promote.

python train.py             run the lifecycle and write lifecycle.json
python train.py rollback    return to the previous champion
"""
import json
import shutil
import sys
from pathlib import Path

import drift
import models
import registry
import simulate

FIRST_LIVE, LAST = 5, 14
WINDOW = 6            # months of labelled history used for training
RECALL_DROP = .05
REFRESH_EVERY = 3       # months; catches changes the drift checks miss


def build_candidate(name, history, known):
    """Train on older labelled months; set the threshold on the newest labelled month."""
    train_months, valid_month = known[:-1][-WINDOW:], known[-1]
    rows = [r for m in train_months for r in history[m]]
    model = models.CANDIDATES[name]().fit(models.matrix(rows), models.labels(rows))
    threshold = models.choose_threshold(model, history[valid_month])
    return dict(name=name, model=model, threshold=threshold, baseline=drift.baseline(rows),
                trained_on=train_months, validated_on=valid_month,
                validation=models.evaluate(model, threshold, history[valid_month]))


def best_candidate(history, known):
    built = [build_candidate(n, history, known) for n in models.CANDIDATES]
    return min(built, key=lambda b: b["validation"]["cost"]), built


def info(bundle, reason):
    keys = ("name", "trained_on", "validated_on", "validation", "threshold")
    return dict({k: bundle[k] for k in keys}, reason=reason)


def lifecycle(root="registry", per_month=20000, log=print):
    history = {m: simulate.month(m, per_month) for m in range(1, LAST + 1)}
    reg = registry.Registry(root)
    if reg.state["versions"]:
        raise ValueError(f"{root} already holds versions; delete it to start a new simulation")
    champion, initial = best_candidate(history, simulate.known_months(FIRST_LIVE, history))
    champion["built_in"] = FIRST_LIVE
    reg.promote(reg.register(champion, info(champion, "initial")))
    frozen = champion
    months = []
    for now in range(FIRST_LIVE, LAST + 1):
        known = simulate.known_months(now, history)
        # Decide about retraining before this month starts, using only the past.
        shifted = [k for k, v in drift.psi(champion["baseline"], history[now - 1]).items()
                   if v >= drift.PSI_LIMIT]
        recent = models.evaluate(champion["model"], champion["threshold"], history[known[-1]])
        degraded = champion["validation"]["recall"] - recent["recall"] > RECALL_DROP
        action = "kept"
        scheduled = now - champion["built_in"] >= REFRESH_EVERY
        if (shifted or degraded or scheduled) and known[-1] != champion["validated_on"]:
            challenger, _ = best_candidate(history, known)
            # Gate: same newest labelled month, which neither model trained on.
            rows = history[known[-1]]
            old = models.evaluate(champion["model"], champion["threshold"], rows)
            new = challenger["validation"]
            challenger["built_in"] = now
            version = reg.register(challenger, info(challenger, "input drift" if shifted else
                                                     "recall drop" if degraded else "scheduled"))
            if known[-1] not in champion["trained_on"] and registry.passes_gate(new, old):
                reg.promote(version)
                champion, action = challenger, f"promoted v{version}"
            else:
                action = f"v{version} rejected"
                champion["built_in"] = now  # wait a full cycle before the next scheduled try
        live = models.evaluate(champion["model"], champion["threshold"], history[now])
        stale = models.evaluate(frozen["model"], frozen["threshold"], history[now])
        months.append(dict(month=now, champion=reg.champion_version(), model=champion["name"],
                           action=action, drifted=", ".join(shifted) or "none",
                           recall=live["recall"], precision=live["precision"], cost=live["cost"],
                           frozen_recall=stale["recall"], frozen_cost=stale["cost"]))
        log(f"month {now}: {action:14} recall {live['recall']:.3f} (frozen {stale['recall']:.3f})")
    return dict(
        initial_comparison=[dict(model=b["name"], **b["validation"]) for b in initial],
        months=months,
        total_cost=round(sum(m["cost"] for m in months), 2),
        frozen_total_cost=round(sum(m["frozen_cost"] for m in months), 2))


if __name__ == "__main__":
    if sys.argv[1:] == ["rollback"]:
        print("Champion is now version", registry.Registry("registry").rollback())
    else:
        shutil.rmtree("registry", ignore_errors=True)  # generated demo artifacts only
        report = lifecycle()
        Path("lifecycle.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Total cost {report['total_cost']:,.0f} vs frozen {report['frozen_total_cost']:,.0f}")
