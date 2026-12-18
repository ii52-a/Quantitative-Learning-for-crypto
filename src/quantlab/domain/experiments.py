"""Shared, versioned inputs and results for user- and agent-directed runs."""

import json
from datetime import datetime
from hashlib import sha256
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .contract import Filters, Funding
from .market import INTERVALS, DatasetName, MarketInput, Version, interval


class Model(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, str_strip_whitespace=True, allow_inf_nan=False
    )


class Macd(Model):
    """Integer periods. Require fast < slow and slow + signal <= 302."""

    fast: int = Field(default=12, ge=2, strict=True)
    slow: int = Field(default=26, ge=3, strict=True)
    signal: int = Field(default=9, ge=2, strict=True)

    @model_validator(mode="after")
    def check_windows(self) -> Self:
        if self.fast >= self.slow or self.slow + self.signal > 302:
            raise ValueError("Require fast < slow and slow + signal <= 302 (300 warmup bars)")
        return self


StudyId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")]
TrialId = Annotated[str, Field(pattern="^[0-9a-f]{32}$")]
Origin = Literal["agent", "user"]
BarCount = Annotated[int, Field(ge=30, le=1_000_000, strict=True)]


Direction = Literal["long", "short", "both", "reverse"]
MacdStrategy = Literal["macd.long", "macd.short", "macd.both", "macd.reverse"]


class IsolatedRisk(Model):
    """Sizing is decided at the signal close, before the next opening price exists."""

    model_config = ConfigDict(validate_default=True)

    allocation: float = Field(0.9, gt=0, le=1)
    maintenance: float = Field(0.005, ge=0, lt=0.2)
    liquidation_fee: float = Field(0.005, ge=0, lt=0.2)
    funding: Funding | None = Field(None, exclude_if=lambda v: v is None)
    filters: Filters | None = Field(None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def one_funding_source(self):
        if self.funding and self.funding_rate:
            raise ValueError("Choose historical or fixed funding")
        return self

    funding_rate: float = Field(0, ge=-0.1, le=0.1)
    participation: float = Field(0.1, gt=0, le=1)
    max_loss: float = Field(1, gt=0, le=1)
    max_drawdown: float = Field(1, gt=0, le=1)
    max_notional: float = Field(1e12, gt=0, le=1e12)

    def check(self, costs):
        if costs.leverage * self.maintenance >= 1:
            raise ValueError("Initial margin must exceed maintenance margin")
        if costs.fee_rate > 0.05 or costs.slippage_bps > 500:
            raise ValueError("Isolated execution supports fees <= 5% and slippage <= 500 bps")


class Rules(Model):
    risk: IsolatedRisk | None = Field(None, exclude_if=lambda x: x is None)
    confirm: tuple[str, ...] = ()
    mode: Literal["all", "any"] = "all"
    fee_rate: float = Field(default=0.0004, ge=0, lt=1, strict=True)
    slippage_bps: float = Field(default=0, ge=0, lt=10000, strict=True)
    leverage: int = Field(default=5, ge=1, le=125, strict=True)

    @field_validator("confirm")
    @classmethod
    def canonical(cls, values):
        periods = [interval(tf) for tf in values]
        if len(set(periods)) != len(periods):
            raise ValueError("Duplicate confirmation period")
        return tuple(sorted(periods, key=INTERVALS.index))


class Experiment(Rules):
    study_id: StudyId
    origin: Origin
    hypothesis: str = Field(min_length=1, max_length=1000)
    parent_trial_id: TrialId | None = None
    strategy: MacdStrategy = "macd.long"
    bars: BarCount = 2000
    market: MarketInput | None = None
    candidates: tuple[Macd, ...] = Field(default=(Macd(),), min_length=1)

    @model_validator(mode="after")
    def check_strategy(self):
        if self.strategy != "macd.long" or self.risk:
            (self.risk or IsolatedRisk()).check(self)
        if any(p.slow + p.signal > 301 for p in self.candidates):
            raise ValueError("MACD needs a prior histogram value, require slow + signal <= 301")
        elif self.confirm and not self.market:
            raise ValueError("Confirmation periods require a market dataset")
        elif any(
            INTERVALS.index(tf) <= INTERVALS.index(self.market.interval) for tf in self.confirm
        ):
            raise ValueError("Confirmation periods must be higher than the decision interval")
        return self


class Execution(Model):
    strategy: Literal["legacy.macd_long"] = "legacy.macd_long"
    bars: BarCount
    warmup: Literal[300] = 300
    params: Macd
    initial_usdt: Literal[1000] = 1000
    leverage: Literal[5] = 5
    fee_rate: float = Field(default=0.0004, ge=0)
    execution: Literal["legacy_same_close_entry_notional_fees"] = (
        "legacy_same_close_entry_notional_fees"
    )

    def fingerprint(self) -> str:
        # Reuse Phase 0 IDs even though the public v1 schema calls this key schema_version.
        spec = self.model_dump()
        spec["schema"] = spec.pop("schema_version")
        return sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Scenario(Execution):
    """Read-only historical record. No legacy execution path."""

    schema_version: Literal["phase0.legacy.v1"] = "phase0.legacy.v1"
    dataset: Literal["synthetic-triangle-v1"] = "synthetic-triangle-v1"
    synthetic: Literal[True] = True
    symbol: Literal["ETHUSDT"] = "ETHUSDT"
    interval: Literal["30min"] = "30min"


class CatalogScenario(Execution):
    schema_version: Literal["quantlab.market.v1"] = "quantlab.market.v1"
    dataset: DatasetName
    dataset_version: Version
    source: str | None = None
    synthetic: bool
    symbol: str
    interval: str
    start: int
    end_exclusive: int


class MarketScenario(CatalogScenario):
    schema_version: Literal["quantlab.market.v2"] = "quantlab.market.v2"
    strategy: MacdStrategy = "macd.long"
    risk: IsolatedRisk | None = Field(None, exclude_if=lambda x: x is None)
    execution: Literal["next_open_linear_v1", "isolated_minute_v2"] = "next_open_linear_v1"
    confirm: tuple[str, ...]
    mode: Literal["all", "any"]
    slippage_bps: float = Field(ge=0, lt=10000)
    leverage: int = Field(ge=1, le=125)
    fee_rate: float = Field(ge=0, lt=1)

    @model_validator(mode="after")
    def consistent_execution(self):
        if self.execution == "isolated_minute_v2":
            if not self.risk:
                raise ValueError("Isolated scenarios must pin risk settings")
            self.risk.check(self)
        elif self.strategy != "macd.long" or self.risk:
            raise ValueError("Directional strategies require isolated_minute_v2")
        return self


class Summary(Model):
    symbol: str
    k_line: str
    bars: int
    initial: float
    final: float
    net_pnl: float
    gross_pnl: float
    fees: float
    return_pct: float
    trades: int
    win: int
    lose: int
    breakeven: int
    win_rate: float
    avg_trade: float
    stopped: bool


class DirectionStats(Model):
    direction: Direction
    long_trades: int
    short_trades: int
    long_net: float
    short_net: float
    funding_paid: float
    liquidation_penalties: float
    liquidations: int
    rejections: int
    capped_orders: int
    fills: int
    status: Literal["completed", "liquidated", "risk_stop"]


class MarketSummary(Summary):
    isolated: DirectionStats | None = Field(None, exclude_if=lambda x: x is None)
    max_drawdown_pct: float
    exposure_pct: float
    forced_exit: bool


class Trial(Model):
    schema_version: Literal["quantlab.trial.v1"] = "quantlab.trial.v1"
    study_id: StudyId
    trial_id: TrialId
    parent_trial_id: TrialId | None
    origin: Origin
    hypothesis: str
    scenario: Scenario | CatalogScenario | MarketScenario = Field(discriminator="schema_version")
    scenario_id: str
    started_at: datetime
    completed_at: datetime | None = None
    status: Literal["running", "completed", "failed"]
    summary: MarketSummary | Summary | None = None
    error: str | None = None

    @model_validator(mode="after")
    def check_result(self) -> Self:
        if self.scenario_id != self.scenario.fingerprint():
            raise ValueError("Scenario fingerprint mismatch")
        if (self.status == "running") != (self.completed_at is None):
            raise ValueError("Invalid completion time")
        if (self.status == "failed") != (self.error is not None):
            raise ValueError("Invalid error state")
        if (self.status == "completed") != (self.summary is not None):
            raise ValueError("Invalid summary state")
        if self.summary and (self.summary.stopped or self.summary.bars != self.scenario.bars):
            raise ValueError("Incomplete trial")
        return self
