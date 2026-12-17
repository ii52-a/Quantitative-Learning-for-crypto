"""Development-only analysis, cursor stability and finite gap previews."""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quantlab.application import atlas, coverage, search
from quantlab.application.plans import generate
from quantlab.data.catalog import Snapshot, ingest
from quantlab.data.service import shift
from quantlab.data.sources import sample
from quantlab.domain.scope import Scope
from quantlab.domain.search import SearchPlan
from quantlab.infrastructure.exposure import save_external
from quantlab.infrastructure.mapping import MappingStore
from quantlab.infrastructure.settings import workspace
from web_quant.backend.app import app

START = 1735689600000


@pytest.fixture
def plan():
    ingest(
        workspace(), "eth", "ETHUSDT", "sample", sample(9600, START), periods=["5m"], synthetic=True
    )
    return generate("alpha", "eth", None, "1m", ["5m"], ["ema"], [6, 9, 12], "grid", 3, 42)


def test_analysis_filters_cursor_and_rebuild(plan):
    root = workspace()
    web = TestClient(app)
    base = "/api/mapping/"
    assert web.get(base + "stats").json()["evaluations"] == 0
    search.run(root, plan)

    def fetch(name, **params):
        response = web.get(base + name, params=params)
        assert response.status_code == 200, response.text
        return response.json()

    first = fetch("evaluations", higher="5m", indicator="ema", limit=2)
    assert len(first["items"]) == 2 and first["next_cursor"]
    manifest = root / "mapping-analysis/manifest.json"
    old = json.loads(manifest.read_text())
    search.run(root, plan.model_copy(update={"budget": 5}))
    second = fetch(
        "evaluations", higher="5m", indicator="ema", limit=2, cursor=first["next_cursor"]
    )
    assert len(second["items"]) == 1 and not second["next_cursor"]
    assert len({item["eid"] for item in first["items"] + second["items"]}) == 3
    assert web.get(base + "windows", params={"cursor": first["next_cursor"]}).status_code == 422
    assert web.get(base + "evaluations", params={"cursor": first["next_cursor"]}).status_code == 422
    updated = json.loads(manifest.read_text())
    parts = updated["tables"]["evaluations"]["parts"]
    assert len(parts) == 2 and parts[0] == old["tables"]["evaluations"]["parts"][0]
    (manifest.parent / parts[0]["name"]).unlink()
    stats = fetch("stats", source="sample", period="1m", symbol="ETHUSDT", synthetic="true")
    assert stats["evaluations"] == stats["strategies"] == 5
    assert fetch("stats", higher="1m")["evaluations"] == 0
    assert fetch("stats", indicator="rsi")["evaluations"] == 0
    assert fetch("stats", fee_rate=0.0004, leverage=1, slippage_bps=2)["windows"] == 1
    assert len(json.loads(manifest.read_text())["tables"]["evaluations"]["parts"]) == 1
    for view in ["windows", "heatmap", "families"]:
        assert sum(i["evaluations"] for i in fetch(view)["items"]) == 5
    key = first["items"][0]["evaluation_id"]
    another = first["items"][1]["evaluation_id"]
    detail = fetch("evaluations/" + key + "/detail", other=another)
    assert detail["runs"][0]["study_id"] == "alpha"
    assert detail["comparison"]["same_family"] and not detail["comparison"]["same_strategy"]
    assert SearchPlan.model_validate(detail["plan"]).candidates()
    assert fetch("evaluations/" + key + "/similar")["scanned"] == 4


def test_same_start_distinct_splits(plan):
    root = workspace()
    search.run(root, plan)
    market = search.report(root, "alpha")["market"]
    p = plan.model_copy(
        update=dict(
            study_id="other",
            market=plan.market.model_copy(update=dict(start=market["start"])),
            split=plan.split.model_copy(update={"test": 400}),
        )
    )
    search.run(root, p)
    query = atlas.Filters(limit=1)
    first = atlas.browse(root, "windows", query)
    second = atlas.browse(
        root, "windows", query.model_copy(update={"cursor": first["next_cursor"]})
    )
    a, b = first["items"][0], second["items"][0]
    assert a["wid"] != b["wid"] and a["start_ms"] == b["start_ms"]
    assert atlas.browse(root, "heatmap", query)["items"][0]["mean_return"] is None


def test_pinned_offline_preview_and_budget(plan, monkeypatch):
    root = workspace()
    search.run(root, plan)
    before = MappingStore(root).check()
    spec = coverage.prepare(root, Scope(study="alpha", axes=("buy", "sell"), max_new=2))
    monkeypatch.setattr("quantlab.data.sources.download", lambda *a, **kw: pytest.fail("network"))
    monkeypatch.setattr(
        "quantlab.application.search.evaluate_one", lambda *a, **kw: pytest.fail("evaluation")
    )
    (root / "market/eth/HEAD").unlink()
    rows = []
    result = coverage.preview(root, spec, write=rows.append)
    assert result["unique"] == result["target"] == len(rows) == 9
    assert result["mapped"] == 3 and result["gaps"] == 6 and result["coverage"] == 1 / 3
    assert result["remaining"] == 4 and result["budget_cap"] == 2
    assert len(result["cells"]) == 9
    again = coverage.preview(root, coverage.prepare(root, Scope(study="alpha", max_new=9)))
    assert again["scope_id"] == result["scope_id"]
    assert MappingStore(root).check() == before
    with pytest.raises(InterruptedError):
        coverage.preview(root, spec, stop=lambda: True)
    snap = Snapshot(root, "eth", spec["market"]["version"])
    Path(snap.files("5m")[0]).unlink()
    blocked = coverage.preview(root, spec)
    assert blocked["unreplayable"] == 3 and blocked["blocked"] == 6 and blocked["gaps"] == 0
    assert blocked["reasons"] == {"missing_confirmation": 9}


def test_overlap_across_versions_and_sibling_windows(plan):
    root = workspace()
    begin = START + 3000 * 60000

    def preview(**opts):
        return coverage.preview(
            root,
            coverage.prepare(
                root, Scope.model_validate(dict(plan=plan, **{"from": begin}, **opts))
            ),
        )

    result = preview(to=begin + 2 * 60000)
    assert result["target"] == 9 and result["protected"] == 9
    save_external(
        root,
        dict(
            id="other",
            study_id="external",
            market=dict(
                symbol="ETHUSDT",
                dataset="alias",
                interval="15m",
                version="0" * 64,
                start=begin - 900 * 60000,
                end_exclusive=begin - 800 * 60000,
            ),
        ),
    )
    protected = preview()
    assert (
        protected["coverage"] is None and protected["target"] == 0 and protected["protected"] == 9
    )
    assert not MappingStore(root).path.exists()


def test_decimal_axes_and_month_boundary(plan):
    root = workspace()
    raw = plan.model_dump()
    raw["strategy"] = {
        "entry": {"op": "lt", "left": {"indicator": "close"}, "right": "$threshold"},
        "exit": {"op": "gt", "left": {"indicator": "close"}, "right": 2000},
    }
    raw["space"] = {"threshold": [1]}
    spec = coverage.prepare(
        root, Scope(plan=raw, ranges={"threshold": {"start": 0.1, "stop": 0.3, "step": 0.1}})
    )
    assert spec["plan"]["space"]["threshold"] == [0.1, 0.2, 0.3]
    assert coverage.preview(root, spec)["unique"] == 3
    raw["space"] = {"threshold": [1, 1.0, 2]}
    result = coverage.preview(root, coverage.prepare(root, Scope(plan=raw)))
    assert result["raw"] == 3 and result["unique"] == 2
    market = {"interval": "1mo"}
    staged = plan.model_copy(update=dict(market=plan.market.model_copy(update=dict(start=START))))
    windows = list(coverage.windows(staged, market, dict(stop=shift(START, "1mo", 3), step_bars=1)))
    assert [m["start"] for m in windows] == [START, START + 31 * 86400000, START + 59 * 86400000]


def test_job_and_cli_agree(plan):
    search.run(workspace(), plan)
    result = json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "quantlab", "mapping", "plan", "--study", "alpha", "--json"],
            timeout=40,
        )
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/mapping/plans", json={"study": "alpha", "axes": ["buy", "sell"]}
        )
        assert response.status_code == 202, response.text
        job = response.json()["id"]
        for _ in range(250):
            task = client.get("/api/jobs/" + job).json()
            if task["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)
        assert task["status"] == "completed", task
        page = client.get("/api/jobs/" + job + "/result").json()
        assert page["scope_id"] == result["scope_id"] and page["gaps"] == result["gaps"] == 6
        path = f"/api/mapping/plans/{job}/items"
        first = client.get(path + "?state=gap&limit=2").json()
        more = client.get(path + "?state=gap&after=" + str(first["next_after"])).json()
        assert len(more["items"]) == 4
        x, y = first["items"][0]["x"], first["items"][0]["y"]
        assert len(client.get(path, params=dict(x=x, y=y)).json()["items"]) == 1
        assert (
            client.post("/api/mapping/plans", json={"study": "alpha", "to": START}).status_code
            == 422
        )


def test_preview_matches_other_studies_and_missing_registry(plan):
    root = workspace()
    search.run(root, plan)
    search.run(root, plan.model_copy(update=dict(study_id="other", budget=5)))
    args = dict(study="alpha", max_bytes=(plan.split.development + 3) // 4)
    queued = coverage.prepare(root, Scope(**args))
    queued["options"].pop("family_id")  # Enqueued before the optional family filter.
    result = coverage.preview(root, queued)
    assert result["mapped"] == 5 and result["gaps"] == 4
    assert result["budget_cap"] == 1 and result["remaining"] == 3
    family = result["families"][0]["family_id"]
    filtered = coverage.preview(root, coverage.prepare(root, Scope(**args, family_id=family)))
    assert filtered["scope_id"] == result["scope_id"]
    with pytest.raises(ValueError, match="家族"):
        coverage.preview(root, coverage.prepare(root, Scope(**args, family_id="0" * 64)))
    MappingStore(root).path.rename(root / "backup.sqlite3")
    pending = coverage.preview(root, coverage.prepare(root, Scope(**args)))
    assert pending["mapped"] == 0 and pending["unverified"] == 3 and pending["gaps"] == 9
