import json

import pytest
from pydantic import ValidationError

from benchmarks.legacy import digest, scenario
from quantlab.application import experiments
from quantlab.domain.experiments import Experiment, Macd, Scenario
from quantlab.infrastructure.settings import load_request
from quantlab.infrastructure.store import TrialStore


def test_same_scenario_id_as_phase0():
    spec = Scenario(bars=2000, params=Macd())
    assert spec.fingerprint() == digest(scenario(2000, (12, 26, 9)))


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

    monkeypatch.setattr(experiments, "prepare", lambda bars: fail)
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
