"""Deterministic rule identities and parameter-independent family fingerprints."""

from dataclasses import dataclass
from itertools import batched

from .experiments import IsolatedRisk, Macd
from .search import Costs, Factor, Group, Series, digest

# Bump when changing any indicator, time alignment or execution semantics.
ENGINE = "rules.long/next-open-linear/v1"
ISOLATED_ENGINE = "rules/isolated-minute/v2"
INVERSE = {"gt": "le", "ge": "lt", "lt": "ge", "le": "gt"}


def shape(item):
    """Keep timeframes, inputs and operators. Remove tunable numbers."""
    if isinstance(item, dict):
        result = {k: shape(v) for k, v in item.items()}
        if item.get("op") in ("add", "mul"):
            result["args"].sort(key=digest)
        if "rules" in result:
            result["rules"].sort(key=digest)
        return result
    if isinstance(item, (list, tuple)):
        return [shape(child) for child in item]
    return "#" if isinstance(item, (float, int)) else item


def expand_rules(rules, indicators, *, regroup=False):
    """Inline effective indicator specs for inspection and structural comparison."""

    def expand(value):
        if isinstance(value, dict):
            if "indicator_id" in value:
                return indicators[value["indicator_id"]]
            result = {k: expand(v) for k, v in value.items()}
            if regroup and value.get("op") in ("all", "any"):
                # Normalization can flatten multiple legal subgroups into >64 children.
                while len(result["rules"]) > 64:
                    result["rules"] = [
                        dict(op=value["op"], rules=list(group))
                        for group in batched(result["rules"], 64)
                    ]
            return result
        if isinstance(value, list):
            return list(map(expand, value))
        return value

    return expand(rules)


def family_id(rules, indicators):
    return digest(shape(expand_rules(rules, indicators)))


@dataclass(frozen=True)
class Mapping:
    evaluation_id: str
    strategy_id: str
    context: dict
    strategy: dict
    indicators: dict

    @property
    def family_id(self):
        return family_id(self.strategy, self.indicators)


def canonical(node):
    """Only identities valid on finite, closed-bar operands are admissible."""
    op = node["op"]
    if "rules" not in node:
        return node
    children = list(map(canonical, node["rules"]))
    if op == "not":
        child = children[0]
        if child["op"] in INVERSE:
            return {**child, "op": INVERSE[child["op"]]}
        if child["op"] == "not":
            return child["rules"][0]
    elif op in ("all", "any"):
        # Flatten the same connective, eliminate duplicates and dominated bounds.
        flat = {}
        bounds = {}
        for child in children:
            for rule in child["rules"] if child["op"] == op else [child]:
                pred = rule["op"]
                if pred in INVERSE and isinstance(rule["right"], (float, int)):
                    group = (rule["left"]["indicator_id"], pred[0])
                    # For upper bounds AND picks the smallest threshold. Prefer
                    # strict inequalities on ties. OR picks the opposite bound.
                    rank = (rule["right"] if pred[0] == "l" else -rule["right"], pred.endswith("e"))
                    if group not in bounds or (rank < bounds[group][0]) == (op == "all"):
                        bounds[group] = rank, rule
                else:
                    flat[digest(rule)] = rule
        children = [*flat.values(), *(r for _, r in bounds.values())]
        if len(children) == 1:
            return children[0]
    # Preserve multiplicity for voting and never swap entry with exit.
    return dict(op=op, rules=sorted(children, key=digest), minimum=node.get("minimum"))


def leaf_spec(series, interval):
    spec = series.model_dump(exclude_none=True)
    spec.setdefault("interval", interval)
    if series.indicator.startswith("macd"):
        spec.setdefault("macd", Macd().model_dump())
    if series.indicator in ("bb_lower", "bb_upper"):
        spec.setdefault("deviations", 2.0)
    return spec


def expression_spec(node, interval=None):
    """Apply default timeframes before ordering commutative binary operands."""
    if isinstance(node, float):
        return node
    if isinstance(node, Series):
        result = leaf_spec(node, interval)
        if result["interval"] is None:
            del result["interval"]
        return result
    args = [expression_spec(a, interval) for a in node.args]
    if node.op in ("add", "mul"):
        args.sort(key=digest)
    return {**node.model_dump(exclude={"args"}, exclude_none=True), "args": args}


def merkle(expression):
    """Yield each node once, children first. Child hashes preserve argument order."""
    nodes = {}

    def visit(item):
        if isinstance(item, dict) and "args" in item:
            payload = {**item, "args": [visit(child) for child in item["args"]]}
        else:
            payload = item
        key = digest(payload)
        nodes[key] = payload
        return key

    root = visit(expression)
    return root, nodes


def identify(strategy, interval):
    strategy.periods(interval)
    indicators = {}

    def operand(series):
        if isinstance(series, Factor):
            expr = expression_spec(series.expression, series.interval or interval)
            spec = {"indicator": "factor", "expression": expr}
        elif isinstance(series, Series):
            spec = leaf_spec(series, interval)
        else:
            return series
        key = digest(spec)
        indicators[key] = spec
        return {"indicator_id": key}

    def rule(node):
        if isinstance(node, Group):
            return dict(
                op=node.op, rules=[rule(child) for child in node.rules], minimum=node.minimum
            )
        return dict(op=node.op, left=operand(node.left), right=operand(node.right))

    rules = {name: canonical(rule(node)) for name, node in strategy.active()}
    if strategy.direction:
        rules["direction"] = strategy.direction
    return rules, indicators


def from_rules(rules, indicators, context):
    strategy_id = digest(rules)
    return Mapping(digest([context, strategy_id]), strategy_id, context, rules, indicators)


def execution_engine(plan):
    return ISOLATED_ENGINE if plan.isolated else ENGINE


def signature_size(engine, bars):
    per_byte = 2 if engine == ISOLATED_ENGINE else 4
    return (bars + per_byte - 1) // per_byte


def evaluation_context(plan, market, warmup):
    costs = Costs.model_validate(plan.costs.model_dump()).model_dump()
    if plan.isolated:
        costs["risk"] = (plan.costs.risk or IsolatedRisk()).model_dump()
    return dict(
        engine=execution_engine(plan),
        warmup=warmup,
        market={k: v for k, v in market.items() if k != "higher"},
        split=plan.split.model_dump(),
        costs=costs,
    )


def describe(plan, market, strategy, warmup):
    context = evaluation_context(plan, market, warmup)
    return from_rules(*identify(strategy, market["interval"]), context)
