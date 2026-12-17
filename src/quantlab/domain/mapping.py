"""Identities for fully specified, deterministic development simulations."""

from dataclasses import dataclass

from .experiments import Macd
from .search import Group, Series, digest

# Bump when changing any indicator, time alignment or execution semantics.
ENGINE = "rules.long/next-open-linear/v1"


@dataclass(frozen=True)
class Mapping:
    evaluation_id: str
    strategy_id: str
    context: dict
    strategy: dict
    indicators: dict


def describe(plan, market, strategy, warmup):
    indicators = {}

    def operand(series):
        if not isinstance(series, Series):
            return series
        spec = series.model_dump(exclude_none=True)
        spec.setdefault("interval", market["interval"])
        if series.indicator.startswith("macd"):
            spec.setdefault("macd", Macd().model_dump())
        if series.indicator in ("bb_lower", "bb_upper"):
            spec.setdefault("deviations", 2.0)
        key = digest(spec)
        indicators[key] = spec
        return {"indicator_id": key}

    def rule(node):
        if isinstance(node, Group):
            # Boolean grouping is commutative. Preserve multiplicity for voting.
            children = sorted((rule(child) for child in node.rules), key=digest)
            return dict(op=node.op, rules=children, minimum=node.minimum)
        return dict(op=node.op, left=operand(node.left), right=operand(node.right))

    rules = dict(entry=rule(strategy.entry), exit=rule(strategy.exit))
    strategy_id = digest(rules)
    context = dict(
        engine=ENGINE,
        warmup=warmup,
        market={k: v for k, v in market.items() if k != "higher"},
        split=plan.split.model_dump(),
        costs=plan.costs.model_dump(),
    )
    return Mapping(digest([context, strategy_id]), strategy_id, context, rules, indicators)
