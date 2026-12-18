"""Explicit, independently versioned sensitivity assumptions, separate from P3 metrics."""

from typing import Literal

from pydantic import Field, field_validator, model_validator

from .contract import Filters
from .contract import Funding as Settlements
from .experiments import Model
from .market import DatasetName, Version


class Margin(Model):
    version: Literal["isolated.v1"] = "isolated.v1"
    maintenance_rate: float = Field(0.005, ge=0, lt=0.2)


class Liquidation(Model):
    version: Literal["low_trigger.v1"] = "low_trigger.v1"
    penalty_bps: float = Field(50, ge=0, lt=2000)


class Funding(Model):
    version: Literal["utc_fixed.v1"] = "utc_fixed.v1"
    rate_bps: float = Field(1, ge=-1000, le=1000)
    interval_hours: Literal[8] = 8


class Liquidity(Model):
    version: Literal["minute_volume_entry.v1"] = "minute_volume_entry.v1"

    @field_validator("version", mode="before")
    @classmethod
    def legacy_name(cls, value):
        # The isolated engine already used fill-minute volume under the old label.
        return "minute_volume_entry.v1" if value == "prior_volume_entry.v1" else value

    max_participation: float = Field(0.01, gt=0, le=1)


class Stress(Model):
    margin: Margin = Margin()
    liquidation: Liquidation = Liquidation()
    funding: Funding = Funding()
    liquidity: Liquidity = Liquidity()


class Review(Model):
    schema_version: Literal["quantlab.robustness.v1"] = "quantlab.robustness.v1"
    min_total_trades: int = Field(1, ge=0, strict=True)
    worst_fold_floor_pct: float | None = None
    stability_weight: float = Field(1, ge=0)
    fee_multipliers: tuple[float, ...] = Field((1.5, 2.0), max_length=8)
    stress: Stress | None = None
    limit: int = Field(10, ge=1, le=50, strict=True)

    @model_validator(mode="after")
    def validate_shocks(self):
        if any(x < 0 for x in self.fee_multipliers):
            raise ValueError("Fee multipliers must be nonnegative")
        return self


class ExternalMarket(Model):
    filters: Filters | None = Field(None, exclude_if=lambda v: v is None)
    funding: Settlements | None = Field(None, exclude_if=lambda v: v is None)
    dataset: DatasetName
    version: Version
    start: int = Field(ge=0, strict=True)
