import pytest

from quantlab.application import search, versions
from quantlab.application.records import render_html
from quantlab.application.workbench import compile_plan
from quantlab.data.preview import create_preview
from quantlab.domain.scoring import Scoring
from quantlab.domain.search import SearchPlan
from quantlab.domain.workbench import Desk
from quantlab.infrastructure import transfer
from quantlab.infrastructure.records import ReportStore
from quantlab.infrastructure.versions import SimulationReceipt, Versions


def test_versions(tmp_path):
    root = tmp_path / "original"
    create_preview(root)
    desk = Desk(
        study_id="start",
        market=dict(dataset="web-demo", interval="15m"),
        axes=dict(fast=[5, 6, 7, 8, 9]),
        budget=3,
        min_trades=0,
        train=180,
        validation=100,
    )
    plan = SearchPlan.model_validate(compile_plan(root, desk)["plan"])
    search.run(root, plan)
    row = search.report(root, "start")["ranking"][2]
    request = versions.Save(
        study_id="start",
        trial_id=row["trial_id"],
        name="第三名",
        request_key="once",
        note="<script>test</script>",
    )
    first = versions.save(root, request, "cli")
    key = first["id"]
    search.run(root, plan.model_copy(update=dict(budget=5)))
    search.rerank(root, "start", Scoring(objective="return_pct"))
    assert versions.save(root, request, "web") == first
    with pytest.raises(ValueError, match="请求键"):
        versions.save(root, request.model_copy(update=dict(name="duplicate")), "web")
    other = versions.save(
        root, request.model_copy(update=dict(request_key="new", name="other")), "web"
    )
    assert first["family"] != other["family"] and first["fingerprint"] == other["fingerprint"]
    assert Versions(root).get(key)["selected"] == row
    for force in [False, True]:
        result = versions.backtest(root, key, force)
        assert result["folds"] == row["folds"] and result["reused"] != force
    assert len(Versions(root).get(key)["executions"]) == 2
    header = versions.archive(root, key, "cli")
    html = render_html(ReportStore(root).get(header["id"]))
    assert "归档时样本审计" in html and "合成行情" in html
    assert "第三名" in html and "未测试" in html and "<script>" not in html
    receipt = SimulationReceipt(
        session="a" * 32,
        fingerprint=first["fingerprint"],
        start=1000,
        end=3000,
        status="completed",
        overlap=True,
        return_pct=2.4,
    )
    store = Versions(root)
    for _ in range(2):
        store.record_simulation(key, receipt)
    with pytest.raises(ValueError, match="绑定"):
        store.record_simulation(other["id"], receipt)
    assert store.get(other["id"])["tests"] == []
    assert store.get(key)["tests"] == [receipt.model_dump()]
    updated = versions.archive(root, key, "cli")
    assert updated["id"] != header["id"]
    assert "区间重叠" in render_html(ReportStore(root).get(updated["id"]))
    assert "未测试" in render_html(ReportStore(root).get(header["id"]))
    tuning = versions.Tune(study_id="child", ranges={"stop": dict(start=1, stop=5, step=0.2)})
    preview = versions.tune(root, key, tuning)
    assert preview["valid"] == 21
    assert preview["plan"]["space"]["stop"][-1] == 5
    child_plan = SearchPlan.model_validate(preview["plan"])
    with pytest.raises(ValueError, match="子版本"):
        search.preflight(
            root,
            child_plan.model_copy(
                update={"costs": child_plan.costs.model_copy(update={"leverage": 2})}
            ),
        )
    search.run(root, child_plan)
    child = search.report(root, "child")["ranking"][0]
    new = versions.save(
        root,
        versions.Save(
            study_id="child", trial_id=child["trial_id"], name="child", request_key="next"
        ),
        "web",
    )
    assert new["revision"] == 2 and new["parent"] == key and new["family"] == first["family"]
    assert new["changes"] == {"stop": [0, child["params"]["stop"]]}
    assert Versions(root).get(key)["selected"] == row
    target = tmp_path / "copy"
    proposal = transfer.plan([root], target)
    transfer.transfer([root], target, proposal["token"])
    assert Versions(target).get(key) == store.get(key)
    assert versions.backtest(target, key, True)["folds"] == row["folds"]
    (root / "market/web-demo/versions" / (first["market"]["version"] + ".json")).unlink()
    with pytest.raises(ValueError, match="快照"):
        versions.backtest(root, key)
    assert Versions(root).get(key)["executions"][0]["status"] == "failed"
