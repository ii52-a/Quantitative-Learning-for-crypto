"""Declarative long strategies and bounded, discrete research plans."""

import json
from collections.abc import Mapping
from hashlib import sha256
from math import prod
from typing import Annotated, Literal

from pydantic import Field, JsonValue, model_validator

from .experiments import BarCount, Macd, Model, Origin, StudyId
from .market import INTERVALS, MarketInput, interval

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


class Comparison(Model):
    op: Literal["gt", "ge", "lt", "le", "cross_up", "cross_down"]
    left: Series
    right: Series | Number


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


class Strategy(Model):
    entry: Condition
    exit: Condition

    def periods(self):
        def walk(node):
            if isinstance(node, Group):
                for sub in node.rules:
                    yield from walk(sub)
            else:
                for side in (node.left, node.right):
                    if isinstance(side, Series) and side.interval is not None:
                        yield side.interval

        return set(walk(self.entry)) | set(walk(self.exit))


class Split(Model):
    train: BarCount = 1000
    validation: BarCount = 500
    folds: int = Field(2, ge=1, le=100, strict=True)
    test: BarCount = 500

    @property
    def development(self):
        return self.train + self.folds * self.validation

    def windows(self):
        for k in range(self.folds):
            left = k * self.validation
            yield left, left + self.train, left + self.train + self.validation


class Costs(Model):
    initial_usdt: Literal[1000] = 1000
    leverage: int = Field(1, ge=1, le=125, strict=True)
    fee_rate: float = Field(0.0004, ge=0, lt=1, strict=True)
    slippage_bps: float = Field(2, ge=0, lt=10000, strict=True)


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

    def __init__(self, names, rows):
        self.names = names
        self.rows = dict(sorted(rows.items(), key=lambda item: item[1]))

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, key):
        return dict(zip(self.names, self.rows[key], strict=True))


class SearchPlan(Model):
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
    method: Literal["grid", "random", "tpe"] = "grid"
    seed: int = Field(42, ge=0, le=2**32 - 1, strict=True)
    budget: int = Field(20, ge=1, le=50000, strict=True)
    drawdown_weight: float = Field(1, ge=0, strict=True)
    min_trades: int = Field(1, ge=0, strict=True)

    @model_validator(mode="after")
    def bounds(self):
        if self.split.development + self.split.test > 1_000_000:
            raise ValueError("At most 1,000,000 decision bars")
        mandatory = set(references(self.strategy))
        if (
            len(self.space) > 32
            or prod(len(self.space[k]) for k in mandatory if k in self.space) > 50000
        ):
            raise ValueError("Maximum 50,000 active combinations across 32 axes")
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
        return bind(self.strategy, params)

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

        yield from walk(set(references(self.strategy)))

    def candidates(self):
        """Validate every reachable strategy before data access, preserving P4 order."""
        names = sorted(self.space)
        used = set()
        unique = {}
        higher = set()
        for count, indices in enumerate(self.assignments(), 1):
            if count > 50000:
                raise ValueError("Maximum 50,000 active combinations")
            params, strategy = self.expand(indices)
            used.update(params)
            key = digest(strategy.model_dump())
            values = tuple(indices.get(k, 0) for k in names)
            # Grid, random and TPE use the earliest Cartesian representative.
            if key not in unique or values < unique[key]:
                unique[key] = values
            higher.update(strategy.periods())
        if used != set(names):
            raise ValueError("Unused search parameters: " + ", ".join(sorted(set(names) - used)))
        higher.discard(self.market.interval)
        if any(INTERVALS.index(tf) < INTERVALS.index(self.market.interval) for tf in higher):
            raise ValueError("Series interval below decision interval")
        return CandidateIndex(names, unique), sorted(higher, key=INTERVALS.index)
