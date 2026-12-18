"""Explicit settlement series and exchange order filters for isolated accounts."""

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Frozen(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, str_strip_whitespace=True
    )


class Settlement(Frozen):
    at: int = Field(gt=0, strict=True)
    rate: float = Field(ge=-0.1, le=0.1)
    mark: float = Field(gt=0, le=1e12)


class Funding(Frozen):
    source: str = Field(min_length=1, max_length=160)
    symbol: str = Field(min_length=1, max_length=40)
    interval_hours: Literal[1, 2, 4, 8] = 8
    points: tuple[Settlement, ...] = Field(min_length=1)

    @property
    def period(self):
        return self.interval_hours * 3600000

    @model_validator(mode="after")
    def contiguous(self):
        first = self.points[0].at
        if first % self.period or any(
            p.at != first + i * self.period for i, p in enumerate(self.points)
        ):
            raise ValueError("Funding must be UTC aligned, ordered and gap-free")
        return self

    def check(self, start, end, symbol):
        if symbol != self.symbol:
            raise ValueError("Funding symbol differs from market")
        first = start + (-start % self.period)
        if first < end and (self.points[0].at > first or self.points[-1].at + self.period < end):
            raise ValueError("Missing historical funding coverage")

    def point(self, at):
        if at % self.period:
            return None
        index = (at - self.points[0].at) // self.period
        if not 0 <= index < len(self.points):
            raise ValueError("Missing historical funding settlement")
        return self.points[index]


def multiple(value, step, up=False):
    unit = Decimal(str(step))
    count = (Decimal(str(value)) / unit).to_integral_value(
        rounding=ROUND_CEILING if up else ROUND_FLOOR
    )
    return float(count * unit)


class Filters(Frozen):
    tick: float = Field(ge=1e-12, le=1e12)
    step: float = Field(ge=1e-8, le=1e10)
    min_notional: float = Field(ge=0, le=1e12)

    def quantity(self, value):
        return multiple(value, self.step)

    def price(self, value, side, slippage_bps=0):
        value = Decimal(str(value)) * (1 + side * Decimal(str(slippage_bps)) / 10000)
        result = multiple(value, self.tick, up=side > 0)
        if result <= 0:
            raise ValueError("Price below minimum tick")
        return result

    def validate_price(self, value):
        if value and multiple(value, self.tick) != value:
            raise ValueError("Price off tick grid")
