import json
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError

from quantlab.application import experiments
from quantlab.domain.experiments import Experiment, Macd, Scenario
from quantlab.infrastructure.settings import load_request
from quantlab.infrastructure.store import TrialStore


def test_same_scenario_id_as_phase0():
    spec = Scenario(bars=2000, params=Macd())
    historical = json.loads(Path("benchmarks/baselines/d88e0fe.json").read_text())["scenario"]
    assert (
        spec.fingerprint()
        == sha256(
            json.dumps(historical, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"candidates": []},
        {"candidates": [{"fast": True}]},
        {"origin": "unknown"},
        {"hypothesis": "   "},
        {"strategy": "unknown"},
        {"bars": 1},
        {"unknown": 1},
        {"candidates": [{"slow": 300}]},
        {"parent_trial_id": "invalid"},
    ],
)
def test_config_rejects_incompatible_inputs(tmp_path, fields):
    data = {"study_id": "one", "origin": "agent", "hypothesis": "研究", **fields}
    config = tmp_path / "input.json"
    config.write_text(json.dumps(data))
    with pytest.raises(ValidationError):
        load_request(config, None)


def test_failed_trial_persists_and_cannot_be_reused(tmp_path, monkeypatch):
    store = TrialStore(tmp_path)
    request = Experiment(study_id="one", origin="agent", hypothesis="test")

    def fail(spec):
        assert store.recent("one", 1)[0].status == "running"
        raise RuntimeError("simulation failure")

    prepare = experiments.prepare_batch
    monkeypatch.setattr(
        experiments, "prepare_batch", lambda root, request: (fail, prepare(root, request)[1])
    )
    with pytest.raises(RuntimeError, match="simulation failure"):
        list(experiments.run(request, store))
    (failed,) = store.recent("one", 1)
    assert failed.status == "failed" and failed.error == "RuntimeError"
    assert failed.completed_at is not None and failed.summary is None
    with pytest.raises(RuntimeError, match="already finished"):
        store.finish(failed)
    retry = request.model_copy(update={"parent_trial_id": failed.trial_id})
    with pytest.raises(ValueError, match="not complete"):
        list(experiments.run(retry, store))


def test_old_trial_stays_readable_but_cannot_run_again(tmp_path):
    from datetime import UTC, datetime

    from quantlab.domain.experiments import Trial

    baseline = json.loads(Path("benchmarks/baselines/d88e0fe.json").read_text())
    spec = Scenario(bars=2000, params=Macd())
    now = datetime.now(UTC)
    old = Trial(
        study_id="old",
        trial_id="a" * 32,
        parent_trial_id=None,
        origin="user",
        hypothesis="historical",
        scenario=spec,
        scenario_id=spec.fingerprint(),
        started_at=now,
        status="running",
    )
    store = TrialStore(tmp_path)
    store.start(old)
    store.finish(
        Trial.model_validate(
            {
                **old.model_dump(),
                "completed_at": now,
                "status": "completed",
                "summary": baseline["summary"],
            }
        )
    )
    assert store.get(old.trial_id).summary.model_dump() == baseline["summary"]
    with pytest.raises(ValidationError):
        Experiment(study_id="old", origin="user", hypothesis="test", strategy=spec.strategy)


def test_default_experiment_is_pinned_and_replayable(tmp_path):
    from quantlab.application.replay import experiment

    req = Experiment(study_id="new", origin="agent", hypothesis="test", bars=500)
    (trial,) = experiments.run(req, TrialStore(tmp_path))
    assert trial.scenario.synthetic and trial.scenario.strategy == "macd.long"
    assert trial.scenario.execution == "next_open_linear_v1"
    trace = experiment(tmp_path, trial.trial_id, 0, 500)
    assert trace["summary"] == trial.summary.model_dump()
    assert len(trace["times"]) == 500
