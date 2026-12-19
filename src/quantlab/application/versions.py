"""Freeze a particular completed search trial. Ranks and browser state are never identifiers."""

from copy import deepcopy
from math import prod

from pydantic import Field

from quantlab.domain.experiments import Model, StudyId
from quantlab.domain.mapping import ISOLATED_ENGINE, describe
from quantlab.domain.scope import Range
from quantlab.domain.search import SearchPlan, Strategy, digest
from quantlab.domain.simulation import Simulation
from quantlab.domain.workbench import COMMON
from quantlab.infrastructure.search_store import SearchStore
from quantlab.infrastructure.versions import Versions

from . import search


class Save(Model):
    study_id: StudyId
    trial_id: str = Field(pattern="^[a-f0-9]{32}$")
    name: str = Field(min_length=1, max_length=100)
    note: str = Field(default="", max_length=1000)
    request_key: str = Field(min_length=1, max_length=128)


class Tune(Model):
    study_id: StudyId
    ranges: dict[StudyId, Range] = Field(min_length=1, max_length=32)
    budget: int = Field(default=50000, ge=1, le=50000)


def controls(plan, row):
    """Freeze every indexed value, including conditional selectors."""
    return {k: plan.space[k][i] for k, i in row["indices"].items()}


def adjustable(item):
    values = {k: v for k, v in item["params"].items() if type(v) in (int, float)}
    protection = item["rules"].get("protection") or {}
    template = item["plan"]["strategy"].get("protection") or {}
    for key in COMMON:
        if key not in item["plan"]["space"] and not isinstance(template.get(key), str):
            values[key] = protection.get(key, 0)
    return values


def save(root, request, channel):
    store = Versions(root)

    def build():
        meta, rows, _ = search.load(SearchStore(root, request.study_id), trial_id=request.trial_id)
        if not rows:
            raise LookupError("研究中没有该候选")
        row = rows[0]
        plan = SearchPlan.model_validate(meta["plan"])
        params, rules = plan.expand(row["indices"])
        market = meta["market"]
        mapping = describe(plan, market, rules, search.WARMUP)
        if mapping.evaluation_id != row["evaluation_id"] or params != row["params"]:
            raise ValueError("候选指纹与研究不一致")
        parent = store.get(plan.parent_version) if plan.parent_version else None
        if parent and (
            parent["market"] != market
            or parent["plan"]["costs"] != meta["plan"]["costs"]
            or parent["plan"]["split"] != meta["plan"]["split"]
        ):
            raise ValueError("子版本必须继承父版本行情、成本与学习窗口")
        data = dict(
            name=request.name,
            note=request.note,
            channel=channel,
            origin=plan.origin,
            family=parent["family"] if parent else None,
            parent=plan.parent_version,
            study_id=plan.study_id,
            trial_id=request.trial_id,
            engine=ISOLATED_ENGINE,
            fingerprint=mapping.evaluation_id,
            market=market,
            plan=meta["plan"],
            windows=meta["validation_windows"],
            params=params,
            rules=rules.model_dump(mode="json"),
            normalized=mapping.strategy,
            indicators=mapping.indicators,
            selected=row,
            validation=[
                {
                    k: f["validation"][k]
                    for k in ("return_pct", "max_drawdown_pct", "fees", "trades")
                }
                for f in row["folds"]
            ],
        )
        data["adjustable"] = adjustable(data)
        data["changes"] = {}
        if parent:
            for k in sorted(set(data["adjustable"]) | set(parent["adjustable"])):
                before, after = parent["adjustable"].get(k), data["adjustable"].get(k)
                if before != after:
                    data["changes"][k] = [before, after]
        risk = plan.costs.risk
        data["simulation_defaults"] = {
            k: [getattr(risk, k), Simulation.model_fields[k].default]
            for k in ("max_loss", "max_drawdown", "max_notional")
        }
        return data

    return store.save(request.request_key, digest(request.model_dump()), build)


def pinned(root, item):
    if item["engine"] != ISOLATED_ENGINE:
        raise ValueError("保存版本的撮合引擎不可用")
    plan = SearchPlan.model_validate(item["plan"])
    strategy = Strategy.model_validate(item["rules"])
    if describe(plan, item["market"], strategy, search.WARMUP).evaluation_id != item["fingerprint"]:
        raise ValueError("保存版本的计算指纹不一致")
    try:
        evaluator = search.Evaluator(root, plan, item["market"])
    except (FileNotFoundError, LookupError) as exc:
        raise ValueError("原始行情快照缺失，无法复现") from exc
    return evaluator, strategy


def backtest(root, identifier, force=False):
    store = Versions(root)
    item = store.get(identifier)
    try:
        evaluator, strategy = pinned(root, item)
        folds = item["selected"]["folds"]
        if force:
            computed = evaluator.fold_results(
                evaluator.signals.events(strategy), strategy.protection
            )
            if computed != folds:
                raise ValueError("复算结果与保存版本不一致")
        event = store.log(
            identifier,
            status="completed",
            reused=not force,
            fingerprint=item["fingerprint"],
            result_hash=digest(folds),
        )
        return dict(**event, folds=folds)
    except (ValueError, LookupError, OSError) as exc:
        store.log(identifier, status="failed", reused=not force, error=str(exc))
        raise


def child_plan(item, study, budget, axes):
    plan = deepcopy(item["plan"])
    plan.update(study_id=study, parent_version=item["id"], method="grid", budget=budget)
    market = item["market"]
    plan["market"] = {k: market[k] for k in ("dataset", "symbol", "interval", "start", "version")}
    original = SearchPlan.model_validate(item["plan"])
    space = {k: [v] for k, v in controls(original, item["selected"]).items()}
    for k, values in axes.items():
        if k not in item["adjustable"] or any(type(v) not in (int, float) for v in values):
            raise ValueError(f"不可调参数 {k}")
        if k not in space:
            plan["strategy"].setdefault("protection", {})[k] = "$" + k
        space[k] = values
    if prod(map(len, space.values())) > 50000:
        plan.update(numeric_grid=True, method="random")
    else:
        plan.pop("numeric_grid", None)
    plan["space"] = space
    return plan


def check_parent(root, plan):
    """Enforce locked conditions even if a client edits the generated plan."""
    item = Versions(root).get(plan.parent_version)
    axes = {k: v for k, v in plan.space.items() if k in item["adjustable"]}
    expected = child_plan(item, plan.study_id, plan.budget, axes)
    if item["engine"] != ISOLATED_ENGINE or SearchPlan.model_validate(expected) != plan:
        raise ValueError("子版本只能修改可调数值，不能更改行情、规则、成本或评分")


def tune(root, identifier, request):
    item = Versions(root).get(identifier)
    pinned(root, item)
    if request.study_id == item["study_id"] or SearchStore(root, request.study_id).path.exists():
        raise ValueError("微调需要新的研究 ID")
    plan = child_plan(
        item, request.study_id, request.budget, {k: v.values() for k, v in request.ranges.items()}
    )
    compiled = SearchPlan.model_validate(plan)
    candidates, _ = compiled.candidates()
    count = candidates.expansion.get("available", len(candidates))
    if not count:
        raise ValueError("没有可达的参数组合")
    plan["budget"] = min(count, request.budget)
    return dict(plan=plan, valid=count)


def archive(root, identifier, channel):
    from quantlab.infrastructure.exposure import registry_lock
    from quantlab.infrastructure.records import ReportStore

    from .verification import audit

    item = Versions(root).get(identifier)
    market = item["market"]
    row = item["selected"]
    source = dict(
        type="search",
        id=item["study_id"],
        study_id=item["study_id"],
        trial_id=item["trial_id"],
        version_id=identifier,
        title=f"{item['name']} · v{item['revision']}",
        channel=item["channel"],
        origin=item["origin"],
        **{k: market[k] for k in ("symbol", "interval", "synthetic")},
    )
    with registry_lock(root):
        evidence = audit(root, item["study_id"])
        evidence.pop("external")
        # A sealed winner can differ from this saved candidate.
        evidence["independent"] = False
    data = dict(
        audit=evidence,
        plan=item["plan"],
        market=market,
        validation_windows=item["windows"],
        unique=1,
        selected=row,
        ranking=[row] if row["eligible"] else [],
        saved_version=item,
    )
    return ReportStore(root).archive(source, data, channel)
