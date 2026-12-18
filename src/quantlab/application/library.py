"""Resolve immutable factors before study pinning; inspect exact and approximate identity."""

from functools import lru_cache
from heapq import nlargest

from quantlab.domain.mapping import expand_rules, family_id, identify, merkle
from quantlab.domain.market import INTERVALS, interval
from quantlab.domain.search import Strategy, digest
from quantlab.infrastructure.registry import Registry


def expand_references(root, data):
    """Persist a standalone plan. A later registry change cannot alter its meaning."""
    registry = Registry(root)

    @lru_cache(maxsize=256)
    def resolve(name, version):
        return registry.factor(name, version)["expression"]

    def walk(value):
        if isinstance(value, list):
            return [walk(a) for a in value]
        if isinstance(value, dict):
            if value.get("indicator") == "factor" and "name" in value:
                name, version = value["name"], value.get("version")
                if (
                    not isinstance(name, str)
                    or type(version) is not int
                    or not 1 <= version <= 2147483647
                ):
                    raise ValueError("Named factors need a name and a pinned positive version")
                if set(value) - {"indicator", "name", "version", "interval"}:
                    raise ValueError("Use a registered factor or an inline expression")
                spec = {"indicator": "factor", "expression": resolve(name, version)}
                if "interval" in value:
                    spec["interval"] = value["interval"]
                return spec
            return {k: walk(v) for k, v in value.items()}
        return value

    return walk(data)


def resolve_plan(root, plan):
    return plan.model_copy(
        update=expand_references(root, dict(strategy=plan.strategy, space=plan.space))
    )


def dependencies(root, name, version):
    row = Registry(root).factor(name, version)
    root_key, nodes = merkle(row["expression"])
    return dict(
        factor_id=root_key,
        nodes=nodes,
        inputs=[
            dict(node_id=k, **n)
            for k, n in nodes.items()
            if isinstance(n, dict) and "indicator" in n
        ],
    )


def identity(root, data, period):
    main = interval(period)
    strategy = Strategy.model_validate(expand_references(root, data))
    if any(INTERVALS.index(tf) < INTERVALS.index(main) for tf in strategy.periods(main)):
        raise ValueError("Series interval below decision interval")
    rules, indicators = identify(strategy, main)
    sid = digest(rules)
    family = family_id(rules, indicators)
    return dict(
        strategy_id=sid,
        family_id=family,
        strategy=rules,
        indicators=indicators,
        **Registry(root).identity_status(sid, family),
    )


def materialize(root, key):
    stored = Registry(root).strategy(key)
    return expand_rules(stored["strategy"], stored["indicators"], regroup=True)


def compare(first, second):
    a, b = first["indicators"], second["indicators"]
    return dict(
        same_strategy=first["strategy_id"] == second["strategy_id"],
        same_family=first["family_id"] == second["family_id"],
        changed_rules=[
            k
            for k in ("direction", "entry", "exit", "short_entry", "short_exit", "protection")
            if first["strategy"].get(k) != second["strategy"].get(k)
        ],
        removed=[a[k] for k in sorted(a.keys() - b.keys())],
        added=[b[k] for k in sorted(b.keys() - a.keys())],
    )


def similar(root, evaluation, limit, scan):
    rows = Registry(root).signals(evaluation, scan + 1)
    _, _, reference = next(rows)
    count = 0

    def matches():
        nonlocal count
        for key, sid, bits in rows:
            count += 1
            if count > scan:
                break
            union = (reference | bits).bit_count()
            if union == 0:
                continue
            score = (reference & bits).bit_count() / union
            yield dict(evaluation_id=key, strategy_id=sid, signal_jaccard=score)

    try:
        items = nlargest(limit, matches(), key=lambda row: row["signal_jaccard"])
    finally:
        rows.close()
    return dict(
        evaluation_id=evaluation,
        scope="development",
        scanned=min(count, scan),
        truncated=count > scan,
        recommendations=items,
    )
