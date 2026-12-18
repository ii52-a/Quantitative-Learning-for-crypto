"""Generate fresh, reproducible synthetic acceptance evidence in a private workspace."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from quantlab.application import experiments, search, simulation
from quantlab.cli.search import read
from quantlab.data.bars import MINUTE
from quantlab.data.catalog import ingest
from quantlab.data.sources import sample
from quantlab.domain.market import timestamp
from quantlab.domain.simulation import Simulation, Step
from quantlab.infrastructure import transfer
from quantlab.infrastructure.settings import load_request
from quantlab.infrastructure.simulation import digest
from quantlab.infrastructure.store import TrialStore


def build(folder):
    root = folder / "research"
    request = load_request(Path("configs/default.yaml"), ["12,26,9"])
    (trial,) = experiments.run(request, TrialStore(root), actor="agent")
    t = timestamp("2025-01-01")
    v = ingest(root, "demo", "ETHUSDT", "sample", sample(10080, t), periods=["5m"], synthetic=True)[
        "version"
    ]
    c = Simulation(
        dataset="demo", version=v, start=t + 300 * MINUTE, end=t + 345 * MINUTE, owner="script"
    )
    s = simulation.create(root, c)
    for i in range(45):
        actions = {
            0: [dict(op="order", side="buy", qty=0.01)],
            15: [dict(op="reverse", qty=0.01)],
            30: [dict(op="order", side="buy", qty=0.01, reduce_only=True)],
        }
        s = simulation.apply(
            root,
            s["id"],
            Step(
                round=i,
                key=f"step{i}",
                actor="script",
                minutes=1,
                reason="contract check",
                risk="synthetic",
                actions=actions.get(i, []),
            ),
        )
    assert s["status"] == "completed" and s["metrics"]["fills"] == 4
    replay = simulation.replay(root, s["id"])
    plan = read(Path("configs/p8-directional.yaml"))
    search.run(root, plan, actor="agent")

    def results(path):
        from quantlab.infrastructure.search_store import SearchStore

        _, rows, _ = search.load(SearchStore(path, plan.study_id), limit=12)
        return {row["evaluation_id"]: row["folds"] for row in rows}

    rows = results(root)
    assert len(rows) == 12 and all(len(folds) == 2 for folds in rows.values())
    target = folder / "verified"
    proposal = transfer.plan([root], target)
    transfer.transfer([root], target, proposal["token"])
    assert results(target) == rows and simulation.replay(target, s["id"]) == replay
    assert TrialStore(target).get(trial.trial_id) == trial
    # Hold execution constant across the P9.2 addition of risk analytics.
    execution = {
        key: [
            {
                part: {k: v for k, v in summary.items() if k != "analytics"}
                for part, summary in fold.items()
            }
            for fold in folds
        ]
        for key, folds in rows.items()
    }
    previous = json.loads(Path("benchmarks/baselines/isolated-macd-p91.json").read_text())
    assert digest(execution) == previous["folds_hash"]
    return dict(
        synthetic=True,
        source="sample",
        version=v,
        summary=trial.summary.model_dump(),
        simulation=dict(rounds=45, metrics=replay["metrics"], account=replay["account"]),
        evaluations=len(rows),
        segments=48,
        folds_hash=digest(rows),
    )


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(build(Path(folder)), indent=2, sort_keys=True))
