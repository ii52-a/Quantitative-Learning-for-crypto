"""Exercise the actual snapshot, journal and action contracts, including independent processes."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import polars as pl
import pytest
from fastapi.testclient import TestClient

from quantlab.application import simulation as sim
from quantlab.application.records import freeze
from quantlab.data.catalog import ingest
from quantlab.domain.simulation import Control, Simulation, Step
from quantlab.infrastructure.exposure import overlaps
from quantlab.infrastructure.records import ReportStore
from quantlab.infrastructure.settings import workspace
from web_quant.backend.app import app

T = 1735689600000
M = 60000
BASE = (100, 101, 99, 100)


def prepare(rows, name="price", start=T, **opts):
    data = [(*prices, start + (i - 5) * M, 100) for i, prices in enumerate([BASE] * 5 + rows)]
    f = pl.DataFrame(
        data, schema=["open", "high", "low", "close", "open_time", "volume"], orient="row"
    )
    version = ingest(workspace(), name, "ETHUSDT", "sample", f, synthetic=True)["version"]
    return Simulation(
        dataset=name,
        version=version,
        start=start,
        end=start + len(rows) * M,
        warmup=5,
        window=3,
        **{"slippage_bps": 0, **opts},
    )


def request(s, *actions, minutes=1, **extra):
    return Step.model_validate(
        dict(
            round=s["round"],
            key="k" + str(s["round"]),
            reason="observe",
            risk="limited",
            actor="human",
            minutes=minutes,
            actions=actions,
            **extra,
        )
    )


def step(s, *actions, **extra):
    return sim.apply(workspace(), s["id"], request(s, *actions, **extra))


def order(qty, **kw):
    return dict(op="order", side="buy" if qty > 0 else "sell", qty=abs(qty), **kw)


def test_fees_and_replay():
    c = prepare([(2010, 2020, 1999, 2010), (2050, 2051, 2049, 2050), BASE], initial=5000)
    s = sim.create(workspace(), c)
    s = step(s, order(2, limit=2000, post_only=True), minutes=3)
    assert s["clock"] == T + M and s["qty"] == 2 and s["metrics"]["maker"] == 0.8
    s = step(s, dict(op="leverage", value=4), order(-2, reduce_only=True))
    assert s["metrics"]["taker"] == pytest.approx(1.64)
    assert s["cash"] == pytest.approx(5097.56)
    assert sim.replay(workspace(), s["id"])["matched"]
    assert step(s)["status"] == "completed"


def test_jump_ambiguity_and_future_boundary():
    rows = [BASE] * 17 + [(100, 110, 90, 100)] + [BASE] * 42

    def run(name, tail, jump):
        s = sim.create(workspace(), prepare(rows[:18] + [tail] * 42, name))
        s = step(s, order(1, stop=95, take=105), minutes=60)
        while s["clock"] < T + 18 * M:
            s = step(s, minutes=jump, interval=5)
        assert s["clock"] == T + 18 * M and s["metrics"]["ambiguous"] == 1
        assert s["events"][0]["price"] == 95 and not s["qty"]
        assert all(r["available_at"] <= s["clock"] for r in s["bars"])
        return {k: s[k] for k in ("events", "bars", "metrics", "cash", "visible_hash")}

    assert run("one", BASE, 1) == run("two", (400, 500, 390, 450), 60)


def test_short_partial_replace_gap_and_rejection():
    s = sim.create(
        workspace(), prepare([BASE] * 5 + [(110, 111, 109, 110), BASE], participation=0.01)
    )
    s = step(s, order(-2, limit=100, post_only=True))
    assert not s["qty"] and s["events"][0]["event"] == "rejected"
    s = step(s, order(-2, limit=105))
    assert s["account"]["reserved"] > 210
    s = step(s, dict(op="replace", id=2, order=order(-2, limit=101, stop=105)))
    assert s["qty"] == -1 and s["orders"][0]["qty"] == 1
    s = step(s)
    assert s["qty"] == -2 and s["entry"] == 101
    s = step(s, order(1, reduce_only=True))
    assert s["qty"] == -1
    s = step(s)
    assert s["events"][0]["price"] == 110 and not s["qty"]


def test_limits_funding_and_liquidation():
    c = prepare([BASE, BASE, (70, 71, 68, 69), BASE], start=T - M, funding_rate=0.001)
    s = sim.create(workspace(), c)
    bad = step(s, order(1), dict(op="leverage", value=20))
    assert bad["clock"] == T - M and not bad["orders"]
    s = step(bad, dict(op="leverage", value=5), order(1))
    s = step(s, minutes=3)
    assert s["events"][0]["cost"] == 0.1
    s = step(s)
    assert s["status"] == "liquidated" and s["cash"] == pytest.approx(979.86)
    with pytest.raises(ValueError):
        step(s)


def test_pause_retry_rollback_and_race(monkeypatch):
    s = sim.create(workspace(), prepare([BASE] * 8))
    sid = s["id"]
    req = request(s, order(1))
    with monkeypatch.context() as m:

        def fail(*args):
            real(*args)
            raise OSError("lost worker")

        real = sim.append
        m.setattr(sim, "append", fail)
        with pytest.raises(OSError):
            sim.apply(workspace(), sid, req)
    assert sim.inspect(workspace(), sid) == s
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(lambda _: sim.apply(workspace(), sid, req), range(2))
    assert a == b and a["qty"] == 1
    with pytest.raises(ValueError):
        step(s)
    with pytest.raises(ValueError):
        sim.apply(workspace(), sid, req.model_copy(update={"key": "other"}))
    for action in ("pause", "resume", "cancel"):
        ctl = Control(
            action=action, round=a["round"], key=action, actor="human", reason="test", risk="none"
        )
        a = sim.apply(workspace(), sid, ctl)
        assert a["clock"] == T + M
    assert a["status"] == "cancelled" and not a["qty"]
    assert sim.replay(workspace(), sid)["matched"]
    market = dict(start=T - 20 * M, end_exclusive=T + 8 * M, symbol="ETHUSDT")
    overlap = list(overlaps(workspace(), market))[0]
    assert (overlap["start"], overlap["end_exclusive"]) == (T - 5 * M, T + M)


def test_controlled_web_and_cli(tmp_path):
    c = prepare([BASE] * 6)
    with TestClient(app) as client:
        url = "/api/simulations"
        s = client.post(url, json=c.model_dump()).json()
        sid = s["id"]
        url += "/" + sid
        command = [sys.executable, "-m", "quantlab", "simulation"]
        assert json.loads(subprocess.check_output([*command, "inspect", sid, "--json"])) == s
        action = request(s, order(1), minutes=4).model_dump()
        assert client.post(url + "/step", json={**action, "minutes": 0.1}).status_code == 422
        updated = client.post(url + "/step", json=action).json()
        assert updated["clock"] == T + M
        header = freeze(workspace(), "simulation", sid, channel="cli")
        summary = updated["summary"]
        assert summary == client.get(url + "/history").json()[0]["state"]["summary"]
        frozen = ReportStore(workspace()).get(header["id"])["data"]["summary"]
        assert summary.items() <= frozen.items()
        assert summary["net_pnl"] == round(updated["account"]["equity"] - c.initial, 6)
        assert summary["return_pct"] == round(
            100 * (updated["account"]["equity"] - c.initial) / c.initial, 4
        )
        assert client.get("/api/records?scope=simulation").json()["total"] == 1
        assert (
            client.get("/api/records/reports/" + header["id"] + "?preview=true").status_code == 200
        )
        ctl = dict(
            round=1,
            key="handover",
            actor="human",
            action="handover",
            owner="model",
            reason="test",
            risk="none",
        )
        assert client.post(url + "/control", json=ctl).json()["owner"] == "model"
        out = subprocess.run(
            [*command, "interact", sid, "--model", "test"],
            input="{}\n",
            text=True,
            capture_output=True,
            check=True,
        )
        assert json.loads(out.stdout.splitlines()[-1])["status"] == "paused"
        assert client.post(url + "/replay").json()["matched"]
        assert ReportStore(workspace()).get(header["id"])["data"]["summary"]["steps"] == 1


def test_budget_alert_and_risk():
    s = sim.create(workspace(), prepare([BASE] * 5, budget=1))
    s = step(s, dict(op="alert", price=101), minutes=4)
    assert s["status"] == "paused" and s["clock"] == T + M
    s = sim.create(workspace(), prepare([BASE, (100, 101, 65, 100), BASE], "risk", max_loss=0.02))
    s = step(step(s, order(1)), minutes=2)
    assert s["status"] == "risk_stop" and not s["qty"]


@pytest.mark.parametrize("stage", ["pending", "committed"])
def test_process_loss_and_cross_client_retry(stage):
    s = sim.create(workspace(), prepare([BASE] * 5))
    req = request(s, order(2))
    code = """
import sys,os
from quantlab.application import simulation
from quantlab.domain.simulation import Step
from quantlab.infrastructure.settings import workspace
original=simulation.append
def interrupt(*args):
    original(*args)
    os._exit(23)
if sys.argv[2]=='pending':simulation.append=interrupt
simulation.apply(workspace(),sys.argv[1],Step.model_validate_json(sys.argv[3]))
os._exit(23)
"""
    result = subprocess.run(
        [sys.executable, "-c", code, s["id"], stage, req.model_dump_json()], timeout=15
    )
    assert result.returncode == 23
    assert sim.inspect(workspace(), s["id"])["round"] == int(stage == "committed")
    with TestClient(app) as client:
        url = "/api/simulations/" + s["id"]
        response = client.post(url + "/step", json=req.model_dump())
        assert response.json()["qty"] == 2
        assert client.get(url).json()["metrics"]["fills"] == 1
        assert len(client.get(url + "/history").json()) == 2


def test_weighted_position_margin_and_settlement():
    c = prepare([BASE, (106, 108, 103, 107), BASE, BASE])
    s = sim.create(workspace(), c)
    s = step(s, dict(op="leverage", value=2), order(1))
    s = step(s, order(2))
    assert s["entry"] == 104
    assert s["account"]["margin"] == 156
    s = step(s, dict(op="leverage", value=4))
    assert s["account"]["margin"] == 78
    s = step(s)
    assert s["status"] == "completed" and not s["qty"] and s["metrics"]["forced_exit"]
    assert s["cash"] == pytest.approx(1000 - 12 - (312 + 300) * 0.0004)


def test_exposure_metadata_and_tamper():
    import sqlite3

    c = prepare([BASE] * 6)
    with pytest.raises(ValueError, match="coverage"):
        sim.create(workspace(), c.model_copy(update={"end": c.end + M}))
    first = sim.create(workspace(), c)
    sid = first["id"]
    second = sim.create(workspace(), c)
    assert "overlaps" not in second and "version" not in second["config"]
    assert sim.report(workspace(), second["id"])[1]["overlaps"][0]["study_id"] == sid
    with sqlite3.connect(workspace() / "simulations" / sid / "journal.sqlite3") as db:
        db.execute("UPDATE turns SET checksum='broken'")
    with pytest.raises(ValueError, match="Replay mismatch"):
        sim.replay(workspace(), sid)


def test_model_timeout_pauses_without_trading():
    c = prepare([BASE] * 4, owner="model")
    state = sim.create(workspace(), c)
    with subprocess.Popen(
        [
            sys.executable,
            "-m",
            "quantlab",
            "simulation",
            "interact",
            state["id"],
            "--model",
            "offline",
            "--timeout",
            "1",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        assert json.loads(process.stdout.readline())["round"] == 0
        assert process.wait(timeout=12) == 0
        paused = json.loads(process.stdout.readline())
        assert paused["status"] == "paused" and paused["clock"] == T and not paused["orders"]


def test_closed_trades_ignore_partial_fills_and_open_leg():
    def turn(*quantities):
        return {"state": {"events": [{"event": "fill", "qty": q} for q in quantities]}}

    assert sim.closed_trades([]) == 0
    assert sim.closed_trades([turn(2, -1)]) == 0
    assert sim.closed_trades([turn(2, -1), turn(-1, -3)]) == 1
    assert sim.closed_trades([turn(2, -1), turn(-1, -3), turn(3)]) == 2
