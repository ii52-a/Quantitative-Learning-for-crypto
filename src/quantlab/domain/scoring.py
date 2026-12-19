"""Versioned objectives shared by CLI and Web. Bounds are inclusive, per validation fold."""

from typing import Literal

from pydantic import Field, model_validator

from .experiments import Model

Metric = Literal[
    "return_pct",
    "max_drawdown_pct",
    "payoff",
    "profit_factor",
    "sharpe",
    "risk_return",
    "trades",
    "win_rate",
]
Method = Literal["grid", "random", "tpe", "anneal", "evolution", "hybrid", "auto"]


class SafetyLimits(Model):
    """Eligibility thresholds, separate from account-level execution stops."""

    leverage_cap: int = Field(3, ge=1, le=125, strict=True)
    drawdown_pct: float = Field(20, gt=0, le=100)


class Bounds(Model):
    low: float | None = None
    high: float | None = None

    @model_validator(mode="after")
    def ordered(self):
        if self.low is None and self.high is None:
            raise ValueError("请设置至少一个上下限")
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError("下限不能大于上限")
        return self


class Scoring(Model):
    version: Literal["validation.v1"] = "validation.v1"
    objective: Literal["composite", "return_pct", "risk_return", "sharpe", "payoff", "custom"] = (
        "composite"
    )
    weights: dict[Metric, float] = Field(default_factory=dict)
    limits: dict[Metric, Bounds] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid(self):
        if (self.objective == "custom") != bool(self.weights):
            raise ValueError("仅自定义评分需要权重")
        if any(not 0 < abs(v) <= 10000 for v in self.weights.values()):
            raise ValueError("权重绝对值须大于 0 且不超过 10000")
        return self
