"""Finite, declarative requests for read-only coverage previews."""

from decimal import Decimal
from typing import Self

from pydantic import Field, field_validator, model_validator

from .experiments import Model, StudyId
from .market import Version, timestamp
from .search import SearchPlan


class Range(Model):
    start: Decimal
    stop: Decimal
    step: Decimal = Field(gt=0)

    @field_validator("start", "stop", "step")
    @classmethod
    def precision(cls, value):
        if not -15 <= value.as_tuple().exponent <= 15 or value.adjusted() > 15:
            raise ValueError("Range exceeds supported decimal precision")
        return value

    def values(self):
        if self.start > self.stop or self.stop - self.start >= 50000 * self.step:
            raise ValueError("Expected 1..50000 values per inclusive axis")
        count = int((self.stop - self.start) // self.step) + 1
        values = [self.start + i * self.step for i in range(count)]
        return [int(v) if v == int(v) else float(v) for v in values]


class Scope(Model):
    study: StudyId | None = None
    plan: SearchPlan | None = None
    start: int | None = Field(None, alias="from", ge=0, le=253402300799999)
    stop: int | None = Field(None, alias="to", ge=0, le=253402300799999)
    step_bars: int = Field(1, ge=1, le=1000000, strict=True)
    ranges: dict[StudyId, Range] = Field(default_factory=dict)
    axes: tuple[StudyId, StudyId] | None = None
    max_new: int | None = Field(None, ge=0, strict=True)
    workers: int = Field(2, ge=1, le=32)
    max_seconds: int | None = Field(None, ge=1)
    max_bytes: int | None = Field(None, ge=1)
    family_id: Version | None = None
    family_limits: dict[Version, int] = Field(default_factory=dict)

    @field_validator("start", "stop", mode="before")
    @classmethod
    def utc(cls, value):
        return timestamp(value) if isinstance(value, str) else value

    @model_validator(mode="after")
    def bounded(self) -> Self:
        if (self.plan is None) == (self.study is None):
            raise ValueError("Supply a search plan or a study")
        if self.stop is not None and (self.start is None or self.stop <= self.start):
            raise ValueError("Expected UTC from < to")
        if self.axes and self.axes[0] == self.axes[1]:
            raise ValueError("Choose two distinct parameters")
        if any(v < 0 for v in self.family_limits.values()):
            raise ValueError("Invalid family quota")
        return self
