"""Offline tools for inspecting search coverage without evaluating or sealing trials."""

from quantlab.data.catalog import Snapshot
from quantlab.domain.mapping import describe
from quantlab.domain.search import SearchPlan
from quantlab.infrastructure.mapping import MappingStore
from quantlab.infrastructure.search_store import SearchStore

from .backtest import WARMUP
from .sampling import proposals
from .search import identity, pin, same_plan


def snapshot(root, plan, study):
    """Use the original study pin or a local manifest, never hydrate a moving market."""
    if (plan is None) == (study is None):
        raise ValueError("Choose --config FILE or --study NAME")
    state = SearchStore(root, study if study is not None else plan.study_id).read(history=True)
    if state:
        meta, history, final = state
        if plan is not None and not same_plan(meta, identity(plan)):
            raise ValueError("Study plan changed; use a new study_id")
        plan = plan or SearchPlan.model_validate(meta["plan"])
        if plan.method == "auto" and meta.get("sampler"):
            plan = plan.model_copy(update={"method": meta["sampler"]["method"]})
        candidates, _ = plan.candidates()
        return plan, candidates, meta["market"], history, bool(final)
    if plan is None:
        raise LookupError("Unknown search study")
    candidates, higher = plan.candidates()
    local = Snapshot(root, plan.market.dataset, plan.market.version)
    selector = plan.market.model_copy(update={"version": local.version})
    market = pin(root, plan.model_copy(update={"market": selector}), higher)
    return plan, candidates, market, [], False


def coverage(root, plan, study, limit):
    plan, candidates, market, history, sealed = snapshot(root, plan, study)
    committed = {item["candidate"] for item in history}
    evaluations = {}
    completed_ids = set()
    families = {}
    for key, indices in candidates.items():
        _, strategy = plan.expand(indices)
        mapping = describe(plan, market, strategy, WARMUP)
        evaluation = mapping.evaluation_id
        families.setdefault(mapping.family_id, set()).add(evaluation)
        evaluations.setdefault(evaluation, key)
        if key in committed:
            completed_ids.add(evaluation)
    known = MappingStore(root).known(evaluations)
    missing = evaluations.keys() - known
    examples = []
    for evaluation, key in evaluations.items():
        if len(examples) >= limit:
            break
        if evaluation in missing:
            params, _ = plan.expand(candidates[key])
            examples.append(dict(candidate=key, evaluation_id=evaluation, params=params))
    return dict(
        study_id=plan.study_id,
        market=market,
        sealed=sealed,
        candidates=len(candidates),
        committed=len(history),
        unique_evaluations=len(evaluations),
        mapped=len(known),
        committed_without_mapping=len(completed_ids - known),
        uncovered=len(missing),
        uncovered_examples=examples,
        family_count=len(families),
        families=[
            dict(
                family_id=family,
                unique=len(keys),
                mapped=len(keys & known),
                uncovered=len(keys & missing),
            )
            for family, keys in list(families.items())[:limit]
        ],
    )


def next_candidate(root, plan, study):
    plan, candidates, market, history, sealed = snapshot(root, plan, study)
    available = candidates.expansion.get("available", len(candidates))
    if (
        plan.numeric_grid
        and len(history) == len(candidates)
        and len(history) < min(available, 50000)
    ):
        candidates, _ = plan.model_copy(update={"budget": len(history) + 1}).candidates()
    info = dict(
        study_id=plan.study_id,
        market=market,
        method=plan.method,
        completed=len(history),
        budget=plan.budget,
        unique=available,
    )
    if sealed or len(history) == len(candidates):
        return {**info, "status": "sealed" if sealed else "exhausted", "proposal": None}
    key = next(proposals(plan, candidates, history))
    params, strategy = plan.expand(candidates[key])
    entry = describe(plan, market, strategy, WARMUP)
    return dict(
        **info,
        status="ready" if len(history) < plan.budget else "increase_budget",
        next_budget=len(history) + 1,
        proposal=dict(
            candidate=key,
            params=params,
            strategy=strategy.model_dump(exclude_none=True),
            evaluation_id=entry.evaluation_id,
            strategy_id=entry.strategy_id,
            family_id=entry.family_id,
            mapped=bool(MappingStore(root).known([entry.evaluation_id])),
        ),
    )
