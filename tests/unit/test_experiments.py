import json

import pytest
from pydantic import ValidationError

from quantlab.application import experiments
from quantlab.domain.experiments import Experiment, Macd, MarketScenario
from quantlab.infrastructure.settings import load_request
from quantlab.infrastructure.store import TrialStore


def test_reject_unversioned_or_old_scenario():
    with pytest.raises(ValidationError):
        MarketScenario.model_validate(
            dict(schema_version="phase0.legacy.v1", bars=2000, params=Macd())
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


def test_reject_old_trial_and_execution(tmp_path):
    from quantlab.domain.experiments import Trial

    request = Experiment(study_id="test", origin="agent", hypothesis="schema", bars=50)
    (trial,) = experiments.run(request, TrialStore(tmp_path))
    for key, value in [
        ("schema_version", "quantlab.trial.v1"),
        ("scenario", {**trial.scenario.model_dump(), "execution": "next_open_linear_v1"}),
    ]:
        with pytest.raises(ValidationError):
            Trial.model_validate({**trial.model_dump(), key: value})


def test_default_experiment_is_pinned_and_replayable(tmp_path):
    from quantlab.application.replay import experiment

    req = Experiment(study_id="new", origin="agent", hypothesis="test", bars=500)
    (trial,) = experiments.run(req, TrialStore(tmp_path))
    assert trial.scenario.synthetic and trial.scenario.strategy == "macd.long"
    assert trial.scenario.execution == "isolated_minute_v2"
    trace = experiment(tmp_path, trial.trial_id, 0, 500)
    assert trace["summary"] == trial.summary.model_dump()
    assert len(trace["times"]) == 500
