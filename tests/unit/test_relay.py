"""Synthetic fixtures exercise the contract; no strategy performance claims."""

import json
from copy import deepcopy

import numpy as np
import polars as pl
import pytest
import requests

from quantlab.application import evidence, operator_loop, relay
from quantlab.application import simulation as sim
from quantlab.application.decision_review import review
from quantlab.data.bars import MINUTE as M
from quantlab.data.catalog import ingest
from quantlab.domain.simulation import Simulation, Step

T = 1735689600000
PROBE = dict(when=[dict(feature="position", comparison="ge", value=0)], side="long", horizon=15)


def config(root, n=600, name="bars", price=None, synthetic=False, **policy):
    times = np.arange(-300, n)
    if price is None:
        price = np.full(len(times), 100.0)
    frame = pl.DataFrame(
        dict(
            open_time=T + M * times,
            open=price,
            high=price + 0.1,
            low=price - 0.1,
            close=price,
            volume=np.full(len(times), 100),
        )
    )
    version = ingest(root, name, "ETHUSDT", "fixture", frame, synthetic=synthetic)["version"]
    return Simulation(
        dataset=name,
        version=version,
        start=T,
        end=T + n * M,
        owner="model",
        relay={"models": ["alpha", "beta"], **policy},
    )


def step(root, s, minutes=1, **fields):
    data = dict(
        actor="model",
        model="alpha",
        round=s["round"],
        key="k" + str(s["round"]),
        reason="public summary",
        risk="bounded",
        minutes=minutes,
    )
    return sim.apply(root, s["id"], Step.model_validate({**data, **fields}))


def audit_item(root, s):
    ledger = relay.audit(root, s["id"])
    assert len(ledger["studies"]) == 1
    return next(iter(ledger["studies"].values()))


def test_zero_clock_inquiry_and_model_relay(tmp_path):
    root = tmp_path
    c = config(root)
    s = sim.create(root, c)
    assert not s["reference"]["analogues"]
    inquiry = dict(show="both", probes=[PROBE, PROBE])
    consulted = step(root, s, 0, inquiry=inquiry)
    assert consulted == step(root, s, 0, inquiry=inquiry)
    assert consulted["clock"] == T and consulted["account"] == s["account"]
    assert "_ledger" not in consulted and "public summary" not in json.dumps(consulted)
    assert consulted["reference"]["remaining"]["candidates"] == 7
    [analogue] = consulted["reference"]["analogues"]
    assert analogue["outcome_end"] <= T - 61 * M
    with pytest.raises(ValueError):
        step(root, consulted, 0, actions=[dict(op="alert", price=100)], inquiry=inquiry)
    with pytest.raises(ValueError, match="Unregistered"):
        step(root, consulted, model="gamma")
    citation = dict(id=analogue["id"], stance="disagreed")
    # Citing, rejecting or ignoring a reference must not constrain trading.
    s = step(
        root,
        consulted,
        model="beta",
        inquiry=dict(citations=[citation]),
        actions=[dict(op="order", side="sell", qty=1)],
    )
    assert s["qty"] == -1 and s["clock"] == T + M
    with pytest.raises(ValueError, match="Citation"):
        step(root, s, inquiry=dict(citations=[citation]))
    assert sim.replay(root, s["id"])["matched"]


def test_no_future_or_unverified_notes(tmp_path):
    results = []
    for tail, name in [(100, "steady"), (300, "shock")]:
        c = config(tmp_path, name=name, price=np.r_[np.full(330, 100.0), np.full(570, float(tail))])
        s = step(tmp_path, sim.create(tmp_path, c), 30, inquiry=dict(show="both"))
        results.append(s["reference"])
        with pytest.raises(ValueError):
            step(tmp_path, s, inquiry={"experience": "guaranteed", "grade": "L4"})
    assert results[0] == results[1]


def test_prospective_latency_and_negative_outcome(tmp_path):
    s = sim.create(tmp_path, config(tmp_path, 23000))
    s = step(tmp_path, s, 76, inquiry=dict(probes=[PROBE]))
    assert audit_item(tmp_path, s)["n"] == 0
    s = step(tmp_path, s)
    assert audit_item(tmp_path, s)["n"] == 1
    s = step(tmp_path, s, 22000, inquiry=dict(show="evidence"))
    result = audit_item(tmp_path, s)
    assert result["n"] == 240 and result["grade"] == "L5"
    assert result["tests"][0]["mean_bps"] < 0
    assert not s["reference"]["evidence"]
    assert sim.replay(tmp_path, s["id"])["matched"]


def rising(root):
    # Deliberately fabricated prices for a positive-control test of the software.
    prices = np.full(300 + 23000, 100.0)
    for i in range(250):
        prices[300 + 61 + 91 * i + 14] = 101
    return config(root, 23000, price=prices)


def test_verified_only_on_request_explicit_handoff_and_unconstrained_action(tmp_path):
    root = tmp_path
    c = rising(root)
    parent = c.model_copy(update={"end": T + 22000 * M})
    s = step(root, sim.create(root, parent), 22000, inquiry=dict(probes=[PROBE]))
    assert s["status"] == "completed" and not s["reference"]["evidence"]
    assert audit_item(root, s)["grade"] == "L3"
    policy = c.relay.model_copy(update={"models": ("beta",), "parent": s["id"]})
    child = c.model_copy(update={"start": parent.end, "relay": policy})
    with pytest.raises(ValueError, match="Incompatible"):
        sim.create(root, child.model_copy(update={"taker": 0.01}))
    other = sim.create(root, child)
    assert not other["reference"]["evidence"]
    other = step(root, other, 0, model="beta", inquiry=dict(show="evidence"))
    [card] = other["reference"]["evidence"]
    assert card["spec"]["side"] == "long" and card["validation"][0]["lower_bps"] > 2
    other = step(root, other, model="beta", actions=[dict(op="order", side="sell", qty=1)])
    assert other["qty"] == -1 and not other["reference"]["evidence"]
    assert sim.replay(root, other["id"])["matched"]


def test_conflict_and_expiration(tmp_path):
    c = rising(tmp_path)
    s = step(tmp_path, sim.create(tmp_path, c), 22000, inquiry=dict(probes=[PROBE]))
    ledger = relay.audit(tmp_path, s["id"])
    item = next(iter(ledger["studies"].values()))
    other = deepcopy(item)
    other["spec"]["side"] = "short"
    ledger["studies"]["opposite"] = other
    assert evidence.references(ledger, {"position": 0.5}, s["clock"])[0]["conflict"]
    assert not evidence.references(ledger, {"position": 0.5}, item["expires"])
    assert not evidence.references(ledger, {"position": 0.5}, item["available"] - 1)


def test_contamination_synthetic_and_budget(tmp_path):
    c = config(tmp_path, max_requests=1, max_candidates=1)
    first = step(tmp_path, sim.create(tmp_path, c))
    s = step(tmp_path, sim.create(tmp_path, c), 100, inquiry=dict(probes=[PROBE]))
    assert audit_item(tmp_path, s)["reason"] == "overlap"
    assert sim.replay(tmp_path, s["id"])["matched"]
    with pytest.raises(ValueError, match="budget"):
        step(tmp_path, s, inquiry=dict(probes=[PROBE]))
    with pytest.raises(ValueError, match="Candidate"):
        step(tmp_path, first, inquiry=dict(probes=[PROBE, {**PROBE, "side": "short"}]))
    assert sim.inspect(tmp_path, first["id"]) == first
    root = tmp_path / "other"
    s = step(root, sim.create(root, config(root, synthetic=True)), inquiry=dict(probes=[PROBE]))
    assert audit_item(root, s)["reason"] == "synthetic"


def test_review_has_no_lookahead_or_journal_effects(tmp_path):
    root = tmp_path
    s = sim.create(root, config(root, primary_minutes=15))
    s = step(
        root, s, 60, actions=[dict(op="leverage", value=4), dict(op="order", side="buy", qty=2)]
    )
    assert s["clock"] == T + M
    item = review(root, s["id"])["decisions"][0]
    assert item["status"] == "immature" and "arms" not in item
    s = step(root, s, 14)
    item, later = review(root, s["id"])["decisions"]
    assert later["status"] == "immature"
    arms = item["arms"]
    assert set(arms) >= {
        "as_submitted",
        "unchanged",
        "wait_1m",
        "wait_3m",
        "half_size",
        "half_leverage",
        "opposite",
        "stop_2atr",
    }
    assert arms["unchanged"]["pnl"] == 0
    assert arms["half_size"]["pnl"] == pytest.approx(arms["as_submitted"]["pnl"] / 2)
    assert arms["as_submitted"]["fees"] > 0
    assert sim.inspect(root, s["id"]) == s


def test_drive_fails_closed_and_reserves_output(monkeypatch, tmp_path):
    c = config(tmp_path, token_budget=2048)
    s = sim.create(tmp_path, c)
    endpoint = "http://localhost:9999/chat/completions"

    def mock(url, **kwargs):
        assert url == endpoint
        payload = kwargs["json"]
        assert payload["max_tokens"] == 1024 and "secret" not in str(payload)
        assert c.version not in str(payload) and "_ledger" not in str(payload)
        response = requests.Response()
        response.status_code = 200
        body = dict(minutes=1, reason="brief", risk="flat")
        response._content = json.dumps(
            {"choices": [dict(finish_reason="stop", message=dict(content=json.dumps(body)))]}
        ).encode()
        return response

    monkeypatch.setattr(requests, "post", mock)
    s = operator_loop.run(tmp_path, s["id"], "alpha", endpoint, 1, 10, "secret")
    assert s["wake"] == "generation_budget" and s["status"] == "paused" and s["steps"] == 2

    def fail(*args, **kwargs):
        raise requests.Timeout("secret")

    monkeypatch.setattr(requests, "post", fail)
    s = sim.create(tmp_path, c)
    s = operator_loop.run(tmp_path, s["id"], "alpha", endpoint, 1, 2, "secret")
    assert s["status"] == "paused" and s["clock"] == T
    assert "secret" not in json.dumps(sim.history(tmp_path, s["id"]))


def test_session_pair_is_descriptive_only(tmp_path):
    from quantlab.application.decision_review import compare

    c = config(tmp_path)
    a = step(tmp_path, sim.create(tmp_path, c), 600)
    b = c.model_copy(update={"relay": c.relay.model_copy(update={"access": "plain"})})
    s = sim.create(tmp_path, b)
    assert "market" not in s["reference"]
    s = step(tmp_path, s, 600)
    result = compare(tmp_path, s["id"], a["id"])
    assert not result["promotion"] and result["delta"]["net_pnl"] == 0
    with pytest.raises(ValueError, match="different access"):
        compare(tmp_path, s["id"], s["id"])


def test_drift_minimum_effect_and_independence(tmp_path):
    c = config(tmp_path)
    blocks = [[100 + i, 90 + i] for i in range(20)]
    assert evidence.estimate(blocks, c.relay)["effective_n"] < 200
    ledger = relay.seed(tmp_path, c)
    from quantlab.domain.relay import Probe

    evidence.register(c, ledger, [Probe.model_validate(PROBE)], T)
    study = next(iter(ledger["studies"].values()))
    for i in range(440):
        evidence.sample(study, c.relay, T + i, T + i + 1, 10, 5, 20, 1 if i < 240 else 12)
    assert study["grade"] == "L4"
    for i in range(20):
        evidence.sample(study, c.relay, T + 440 + i, T + 441 + i, -5, -10, 20, 1)
    assert study["grade"] == "L5" and study["reason"] == "two_adverse_blocks"


def test_normalized_definition_and_request_limit(tmp_path):
    c = config(tmp_path, max_requests=1)
    terms = [*PROBE["when"], dict(feature="return_bps", comparison="lt", value=20)]
    one = {**PROBE, "when": terms}
    two = {**PROBE, "when": terms[::-1]}
    s = step(tmp_path, sim.create(tmp_path, c), 0, inquiry=dict(probes=[one, two]))
    assert audit_item(tmp_path, s)["n"] == 0
    with pytest.raises(ValueError, match="Research disabled"):
        step(tmp_path, s, 0, inquiry=dict(probes=[one]))
    # Exhausted research does not exhaust the action budget.
    assert step(tmp_path, s, 1, actions=[dict(op="order", side="buy", qty=1)])["qty"] == 1


def test_clock_stride_invariance_and_stale_references(tmp_path):
    results = []
    for i in range(2):
        root = tmp_path / str(i)
        c = rising(root)
        s = step(root, sim.create(root, c), 0, inquiry=dict(probes=[PROBE]))
        for n in [22000] if i == 0 else [77, 250, 173, 20000, 1500]:
            s = step(root, s, n, inquiry=dict(show="evidence"))
        item = audit_item(root, s)
        results.append((item, s["reference"]["evidence"]))
        assert not evidence.references({"studies": {"a": item}}, {"position": -1}, s["clock"])
        item = deepcopy(item)
        item["next_at"] = item["expires"] + M
        evidence.update(None, c, item, item["expires"])
        assert item["grade"] == "L5" and item["reason"] == "expired"
    assert results[0] == results[1]


def test_resets_clock_and_does_not_inject_old_opinions(tmp_path):
    s = sim.create(tmp_path, config(tmp_path))
    s = step(
        tmp_path,
        s,
        1,
        actions=[dict(op="order", side="sell", qty=1)],
        reason="go long forever",
        risk="nothing matters",
    )
    s = step(tmp_path, s, 0, inquiry=dict(show="both"), model="beta")
    assert s["clock"] == T + M and not s["events"]
    assert s["reference"]["account"]["recent_fills"][0]["qty"] == -1
    assert "forever" not in json.dumps(s) and "nothing matters" not in json.dumps(s)


def test_evidence_audit_tracks_later_disclosure(tmp_path):
    from quantlab.infrastructure.exposure import disclose

    c = config(tmp_path, n=2)
    s = sim.create(tmp_path, c)
    s = step(tmp_path, s, minutes=2, inquiry=dict(probes=[PROBE]))
    receipt = relay.evidence_audit(tmp_path, s["id"])
    assert receipt["checksum"] == sim.replay(tmp_path, s["id"])["checksum"]
    assert receipt["studies"][0]["n"] == 0 and not receipt["blockers"]
    disclose(tmp_path, "ETHUSDT", T, T + M, "review")
    again = relay.evidence_audit(tmp_path, s["id"])
    assert again["blockers"] == ["overlap"] and again["checksum"] == receipt["checksum"]
