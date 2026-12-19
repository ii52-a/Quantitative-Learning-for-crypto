"""Declarative directional strategies and bounded, discrete research plans."""

import json
from collections.abc import Mapping
from hashlib import sha256
from math import prod
from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from .experiments import BarCount, Direction, IsolatedRisk, Macd, Model, Origin, StudyId
from .market import INTERVALS, MarketInput, interval
from .scoring import Method, SafetyLimits, Scoring

Period = Annotated[int, Field(ge=2, le=299, strict=True)]
Number = Annotated[float, Field(strict=True)]


class Series(Model):
    indicator: Literal[
        "open",
        "high",
        "low",
        "close",
        "volume",
        "ema",
        "rsi",
        "atr",
        "bb_upper",
        "bb_lower",
        "bb_middle",
        "macd",
        "macd_signal",
        "macd_hist",
    ]
    interval: str | None = None
    period: Period | None = None
    deviations: Number | None = Field(None, gt=0)
    macd: Macd | None = None

    @model_validator(mode="after")
    def check(self):
        if self.interval is not None and interval(self.interval) != self.interval:
            raise ValueError("Use canonical intervals")
        uses_period = self.indicator in ("ema", "rsi", "atr") or self.indicator.startswith("bb_")
        if uses_period != (self.period is not None):
            raise ValueError("Only EMA, RSI, ATR and Bollinger bands require period")
        if self.macd and (
            not self.indicator.startswith("macd") or self.macd.slow + self.macd.signal > 301
        ):
            raise ValueError("macd periods require a MACD indicator and slow + signal <= 301")
        if self.deviations is not None and self.indicator not in ("bb_upper", "bb_lower"):
            raise ValueError("deviations requires an outer band")
        return self


class Expression(Model):
    """Pure causal factor AST. Windows are trailing, in native candle units."""

    op: Literal[
        "add",
        "sub",
        "mul",
        "div",
        "abs",
        "log",
        "delay",
        "diff",
        "rolling_mean",
        "rolling_std",
        "rolling_min",
        "rolling_max",
        "rolling_sum",
        "quantile",
        "zscore",
        "correlation",
        "covariance",
    ]
    args: tuple["Expression | Series | Number", ...] = Field(min_length=1, max_length=2)
    window: int | None = Field(None, ge=1, le=299, strict=True)
    q: Number | None = Field(None, ge=0, le=1)

    @model_validator(mode="after")
    def validate_operation(self):
        arithmetic = self.op in ("add", "sub", "mul", "div")
        binary = arithmetic or self.op in ("correlation", "covariance")
        if len(self.args) != (2 if binary else 1):
            raise ValueError(f"Wrong number of arguments for {self.op}")
        if not arithmetic and any(isinstance(a, float) for a in self.args):
            raise ValueError("Expected candle series")
        if all(isinstance(a, float) for a in self.args):
            raise ValueError("A factor requires at least one series")
        if self.op == "div" and self.args[1] == 0:
            raise ValueError("Division by zero")
        timed = not arithmetic and self.op not in ("log", "abs")
        if timed != (self.window is not None):
            raise ValueError("Only trailing operators require window")
        if self.window == 1 and self.op not in ("delay", "diff"):
            raise ValueError("Rolling windows must span at least two bars")
        if (self.op == "quantile") != (self.q is not None):
            raise ValueError("Only quantile takes q")
        if self.op in ("add", "mul") and digest(self.args_json()[0]) > digest(self.args_json()[1]):
            object.__setattr__(self, "args", self.args[::-1])
        return self

    def args_json(self):
        return [x.model_dump(exclude_none=True) if isinstance(x, Model) else x for x in self.args]

    def leaves(self):
        for child in self.args:
            if isinstance(child, Expression):
                yield from child.leaves()
            elif isinstance(child, Series):
                yield child

    def history(self):
        def lookback(arg):
            if isinstance(arg, Expression):
                return arg.history()
            if isinstance(arg, Series):
                if arg.indicator.startswith("macd"):
                    params = arg.macd or Macd()
                    return params.slow + params.signal - 1
                if arg.period:
                    return arg.period + int(arg.indicator in ("rsi", "atr"))
                return 1
            return 0

        extra = (self.window or 1) - 1 + int(self.op in ("delay", "diff"))
        return max(map(lookback, self.args)) + extra


class Factor(Model):
    indicator: Literal["factor"]
    interval: str | None = None
    expression: Expression

    @model_validator(mode="after")
    def validate_factor(self):
        if self.interval is not None and interval(self.interval) != self.interval:
            raise ValueError("Use canonical intervals")
        if self.expression.history() > 300:
            raise ValueError("Factor requires more than 300 warmup bars")
        return self


class FactorDefinition(Model):
    name: StudyId
    version: int = Field(ge=1, le=2147483647, strict=True)
    expression: Expression

    @model_validator(mode="after")
    def validate_definition(self):
        Factor(indicator="factor", expression=self.expression)
        return self


class Comparison(Model):
    op: Literal["gt", "ge", "lt", "le", "cross_up", "cross_down"]
    left: Series | Factor
    right: Series | Factor | Number

    @model_validator(mode="before")
    @classmethod
    def reverse_scalar(cls, value):
        if isinstance(value, dict) and type(value.get("left")) in (int, float):
            inverse = {
                "gt": "lt",
                "lt": "gt",
                "le": "ge",
                "ge": "le",
                "cross_up": "cross_down",
                "cross_down": "cross_up",
            }
            if value.get("op") in inverse and isinstance(
                value.get("right"), (dict, Series, Factor)
            ):
                return {
                    **value,
                    "left": value["right"],
                    "right": value["left"],
                    "op": inverse[value["op"]],
                }
        return value


class Group(Model):
    op: Literal["all", "any", "not", "vote"]
    rules: tuple["Condition", ...] = Field(min_length=1, max_length=64)
    minimum: int | None = Field(None, ge=1, strict=True)

    @model_validator(mode="after")
    def check(self):
        if self.op == "not" and len(self.rules) != 1:
            raise ValueError("not takes one rule")
        if (self.op == "vote") != (self.minimum is not None) or (self.minimum or 0) > len(
            self.rules
        ):
            raise ValueError("Only vote requires minimum between 1 and the rule count")
        return self


Condition = Annotated[Comparison | Group, Field(discriminator="op")]


class Protection(Model):
    """Distances in percent of actual fills or multiples of the prior closed ATR."""

    stop: float = Field(0.0, ge=0, lt=100)
    take: float = Field(0.0, ge=0, lt=100)
    atr_period: Period | None = None
    trail: float = Field(0.0, ge=0, lt=100)
    breakeven: float = Field(0.0, ge=0, lt=100)
    hold: int = Field(0, ge=0, le=1000000, strict=True)
    cooldown: int = Field(0, ge=0, le=1000000, strict=True)


class Strategy(Model):
    protection: Protection | None = Field(None, exclude_if=lambda x: x is None)
    entry: Condition | None = Field(None, exclude_if=lambda x: x is None)
    exit: Condition | None = Field(None, exclude_if=lambda x: x is None)
    direction: Direction = "long"
    short_entry: Condition | None = Field(None, exclude_if=lambda x: x is None)
    short_exit: Condition | None = Field(None, exclude_if=lambda x: x is None)

    @model_validator(mode="after")
    def directions(self):
        rule = self.protection
        if rule and not (rule.stop or rule.take):
            # Disabled protection must share the plain strategy's identity.
            if not (rule.hold or rule.cooldown or rule.trail or rule.breakeven):
                object.__setattr__(self, "protection", None)
            elif rule.atr_period:
                object.__setattr__(self, "protection", rule.model_copy(update={"atr_period": None}))
        if (self.short_entry is None) != (self.short_exit is None):
            raise ValueError("Provide short_entry and short_exit together")
        if (self.entry is None) != (self.exit is None):
            raise ValueError("Provide entry and exit together")
        if not self.entry and not (self.direction == "short" and self.short_entry):
            raise ValueError("Require entry and exit, or short-only rules")
        return self

    def active(self):
        if self.direction != "short":
            yield "entry", self.entry
            yield "exit", self.exit
        if self.direction in ("short", "both", "reverse"):
            yield "short_entry", self.short_entry or self.exit
            yield "short_exit", self.short_exit or self.entry

    def periods(self, main=None):
        def walk(node):
            if isinstance(node, Group):
                for sub in node.rules:
                    yield from walk(sub)
            else:
                for side in (node.left, node.right):
                    if isinstance(side, Factor):
                        default = side.interval or main
                        if main:
                            validate_clocks(side.expression, default)
                        for leaf in side.expression.leaves():
                            if leaf.interval or default:
                                yield leaf.interval or default
                    elif isinstance(side, Series) and side.interval:
                        yield side.interval

        return {tf for _, rule in self.active() for tf in walk(rule)}


def validate_clocks(node, default):
    """Mixed clocks can be combined only after each native window is complete."""
    if isinstance(node, Series):
        return {node.interval or default}
    if isinstance(node, float):
        return set()
    clocks = set().union(*(validate_clocks(arg, default) for arg in node.args))
    if node.window and len(clocks) > 1:
        raise ValueError("Apply trailing windows on one native interval before combining clocks")
    return clocks


class Split(Model):
    train: BarCount = 1000
    validation: BarCount = 500
    folds: int = Field(2, ge=1, le=100, strict=True)
    test: BarCount | Literal[0] = 500

    @property
    def development(self):
        return self.train + self.folds * self.validation

    def windows(self):
        for k in range(self.folds):
            left = k * self.validation
            yield left, left + self.train, left + self.train + self.validation


class Costs(Model):
    risk: IsolatedRisk = IsolatedRisk()
    initial_usdt: Literal[1000] = 1000
    leverage: int = Field(1, ge=1, le=125, strict=True)
    fee_rate: float = Field(0.0004, ge=0, le=0.05, strict=True)
    slippage_bps: float = Field(2, ge=0, le=500, strict=True)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def bind(template, params):
    """Resolve references inside selected branches too, tracking only active parameters."""
    active = {}
    nodes = 0

    def resolve(value, path):
        nonlocal nodes
        nodes += 1
        if nodes > 4096:
            raise ValueError("Strategy exceeds 4096 expanded nodes")
        if isinstance(value, dict):
            return {k: resolve(v, path) for k, v in value.items()}
        if isinstance(value, list):
            return [resolve(item, path) for item in value]
        if isinstance(value, str) and value.startswith("$"):
            name = value[1:]
            if name not in params or name in path:
                raise ValueError(f"Unknown or cyclic search parameter {value}")
            active[name] = resolve(params[name], path | {name})
            return active[name]
        return value

    strategy = Strategy.model_validate(resolve(template, set()))
    return active, strategy


def references(value):
    if isinstance(value, str) and value.startswith("$"):
        yield value[1:]
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from references(item)


class CandidateIndex(Mapping):
    """Compact index. Reconstruct public axis IDs only for requested candidates."""

    def __init__(self, names, rows, expansion=None):
        self.expansion = expansion
        self.names = names
        self.rows = (
            rows
            if expansion and expansion.get("stream")
            else dict(sorted(rows.items(), key=lambda item: item[1]))
        )

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, key):
        return dict(zip(self.names, self.rows[key], strict=True))


class Relation(Model):
    left: StudyId
    right: StudyId
    sum_limit: int | None = None

    def accepts(self, params):
        a, b = params[self.left], params[self.right]
        if type(a) not in (int, float) or type(b) not in (int, float):
            raise ValueError("Relations require numeric parameters")
        return a < b if self.sum_limit is None else a + b <= self.sum_limit


class SearchPlan(Model):
    numeric_grid: bool = Field(False, exclude_if=lambda v: not v)

    parent_version: str | None = Field(
        None, pattern="^[a-f0-9]{32}$", exclude_if=lambda x: x is None
    )
    relations: tuple[Relation, ...] = Field((), max_length=32, exclude_if=lambda v: not v)
    schema_version: Literal["quantlab.search.v1"] = "quantlab.search.v1"
    study_id: StudyId
    origin: Origin
    hypothesis: str = Field(min_length=1, max_length=1000)
    market: MarketInput
    costs: Costs = Costs()
    split: Split = Split()
    strategy: dict[str, JsonValue]
    space: dict[StudyId, Annotated[list[JsonValue], Field(min_length=1)]] = Field(
        default_factory=dict
    )
    method: Method = "grid"
    safety: SafetyLimits | None = Field(None, exclude_if=lambda v: v is None)
    scoring: Scoring | None = Field(None, exclude_if=lambda v: v is None)
    seed: int = Field(42, ge=0, le=2**32 - 1, strict=True)
    budget: int = Field(20, ge=1, le=50000, strict=True)
    drawdown_weight: float = Field(1, ge=0, strict=True)
    min_trades: int = Field(1, ge=0, strict=True)

    def active_template(self, direction):
        template = self.strategy
        if direction == "long":
            return {k: v for k, v in template.items() if k not in ("short_entry", "short_exit")}
        if direction == "short" and "short_entry" in template and "short_exit" in template:
            return {k: v for k, v in template.items() if k not in ("entry", "exit")}
        return template

    @model_validator(mode="after")
    def bounds(self):
        if self.split.development + self.split.test > 1_000_000:
            raise ValueError("At most 1,000,000 decision bars")
        mandatory = set(references(self.strategy))
        if self.numeric_grid:
            if (
                self.method not in ("auto", "random", "grid", "hybrid", "evolution")
                or mandatory != set(self.space)
                or any(
                    any(type(x) not in (int, float) for x in axis) or len(set(axis)) != len(axis)
                    for axis in self.space.values()
                )
                or any(
                    (r.left, r.right)
                    not in {
                        ("fast", "slow"),
                        ("slow", "signal"),
                        ("lower", "upper"),
                        ("short_low", "short_high"),
                    }
                    for r in self.relations
                )
                or len({r.left for r in self.relations}) != len(self.relations)
                or any(r.left not in mandatory or r.right not in mandatory for r in self.relations)
                or any(len(self.space.get(k, [])) > 300 for k in ("slow", "fast", "signal"))
            ):
                raise ValueError("Invalid numeric workbench grid")

        if len(self.space) > 32:
            raise ValueError("Maximum 32 axes")
        if prod(map(len, self.space.values())) > 50000:
            # A large conditional space is safe only when every axis is reachable.
            reachable = set(mandatory)
            pending = list(mandatory)
            while pending:
                new = set(references(self.space.get(pending.pop(), []))) - reachable
                reachable.update(new)
                pending.extend(new)
            if set(self.space) - reachable:
                raise ValueError("Unused search parameters in conditional space")
        return self

    def expand(self, indices):
        params = {name: self.space[name][index] for name, index in indices.items()}
        direction = self.strategy.get("direction", "long")
        if isinstance(direction, str) and direction.startswith("$"):
            direction = params.get(direction[1:])
        active, strategy = bind(self.active_template(direction), params)
        self.costs.risk.check(self.costs)
        return active, strategy

    def assignments(self):
        """Walk only active branches, ignoring unused axes of the selected subtree."""
        indices = {}

        def walk(pending):
            if not pending:
                yield indices.copy()
                return
            name = min(pending)
            if name not in self.space:
                raise ValueError(f"Unknown or cyclic search parameter ${name}")
            for i, value in enumerate(self.space[name]):
                indices[name] = i
                yield from walk((pending | set(references(value))) - indices.keys())
                del indices[name]

        direction = self.strategy.get("direction", "long")
        if isinstance(direction, str) and direction.startswith("$"):
            name = direction[1:]
            if name not in self.space:
                raise ValueError(f"Unknown direction parameter {direction}")
            for i, value in enumerate(self.space[name]):
                indices[name] = i
                yield from walk(set(references(self.active_template(value))) - {name})
            return
        yield from walk(set(references(self.active_template(direction))))

    def candidates(self):
        """Validate every reachable strategy before data access, preserving P4 order."""
        names = sorted(self.space)
        used = set()
        unique = {}
        higher = set()
        rejected = 0
        assignments = self.assignments()
        if self.numeric_grid:
            from .large_space import blocks, draw

            groups, size, _, _ = blocks(self.space, self.relations)
            assignments = draw(
                groups,
                size,
                min(50000, self.budget + (63 if self.method in ("hybrid", "evolution") else 0)),
                None if self.method == "grid" else self.seed,
            )
        for count, indices in enumerate(assignments, 1):
            if count > 50000:
                raise ValueError("Maximum 50,000 active combinations")
            if self.relations:
                raw = {name: self.space[name][i] for name, i in indices.items()}
                if any(r.left not in raw or r.right not in raw for r in self.relations):
                    raise ValueError("Unknown or inactive relation axis")
                if not all(r.accepts(raw) for r in self.relations):
                    rejected += 1
                    continue
            params, strategy = self.expand(indices)
            used.update(params)
            key = digest([strategy.direction, {k: v.model_dump() for k, v in strategy.active()}])

            if strategy.protection:
                key = digest([key, strategy.protection.model_dump()])
            values = tuple(indices.get(k, 0) for k in names)
            # Grid, random and TPE use the earliest Cartesian representative.
            if key not in unique or values < unique[key]:
                unique[key] = values
            higher.update(strategy.periods(self.market.interval))
        # A fixed direction may deliberately leave the other side's axes dormant.
        pending = list(references(self.strategy))
        seen = set()
        while pending:
            k = pending.pop()
            if k in seen:
                continue
            seen.add(k)
            pending.extend(references(self.space.get(k, [])))
        used.update(seen & set(names))
        if used != set(names):
            raise ValueError("Unused search parameters: " + ", ".join(sorted(set(names) - used)))
        if not unique:
            raise ValueError("No valid parameter combinations")
        higher.discard(self.market.interval)
        if any(INTERVALS.index(tf) < INTERVALS.index(self.market.interval) for tf in higher):
            raise ValueError("Series interval below decision interval")
        return CandidateIndex(
            names,
            unique,
            dict(
                active=count,
                relation_rejected=rejected,
                duplicates=count - rejected - len(unique),
                valid=len(unique),
                **({"available": size} if self.numeric_grid else {}),
                **(
                    {"stream": True}
                    if self.numeric_grid and self.method in ("hybrid", "evolution")
                    else {}
                ),
            ),
        ), sorted(higher, key=INTERVALS.index)
