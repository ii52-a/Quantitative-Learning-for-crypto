"""Versioned inputs for an offline, single-instrument perpetual simulation."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from quantlab.domain.market import DatasetName, Version, timestamp
from quantlab.domain.relay import Inquiry, Relay

from .contract import Filters, Funding

Actor = Literal["human", "model", "script"]
Price = Annotated[float, Field(gt=0, le=1e12)]
Fraction = Annotated[float, Field(gt=0, le=1)]
Text = Annotated[str, Field(min_length=1, max_length=600)]


class Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_default=True,
        allow_inf_nan=False,
        str_strip_whitespace=True,
        frozen=True,
    )


class Simulation(Contract):
    engine: Literal["isolated.minute.v1"] = "isolated.minute.v1"
    dataset: DatasetName
    version: Version
    start: int
    end: int
    warmup: int = Field(300, ge=2, le=10000)
    window: int = Field(30, ge=2, le=500)
    initial: Price = 1000
    maker: float = Field(0.0002, ge=0, le=0.05)
    taker: float = Field(0.0004, ge=0, le=0.05)
    slippage_bps: float = Field(2, ge=0, le=500)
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
    participation: Fraction = 0.1
    max_leverage: int = Field(10, ge=1, le=125)
    max_notional: Price = 10000
    max_margin: Fraction = 1
    max_drawdown: Fraction = 0.5
    max_loss: Fraction = 0.5
    owner: Actor = "human"
    disclosure: Text = "External data access not excluded"
    relay: Relay | None = Field(None, exclude_if=lambda value: value is None)
    budget: int = Field(1000, ge=1, le=1000000)

    @field_validator("start", "end", mode="before")
    @classmethod
    def utc(cls, v):
        return timestamp(v) if isinstance(v, str) else v

    @model_validator(mode="after")
    def valid(self):
        if self.start % 60000 or self.end % 60000 or not 0 < self.start < self.end:
            raise ValueError("UTC minute boundaries required, start < end")
        if self.relay and self.warmup < 61:
            raise ValueError("Relay requires at least 61 warmup minutes")
        if self.window > self.warmup:
            raise ValueError("Window exceeds warmup")
        return self


class Protect(Contract):
    stop: Price | None = None
    take: Price | None = None


class Order(Protect):
    op: Literal["order"]
    side: Literal["buy", "sell"]
    qty: float = Field(ge=1e-8, le=1e10)
    limit: Price | None = None
    post_only: bool = False
    reduce_only: bool = False

    @model_validator(mode="after")
    def valid(self):
        if self.post_only and self.limit is None:
            raise ValueError("Post-only requires a limit price")
        if self.reduce_only and (self.stop or self.take):
            raise ValueError("Protect a position, not a reduction")
        return self


class Reverse(Contract):
    """Close the entire position before attempting the opposite market order."""

    op: Literal["reverse"]
    qty: float = Field(ge=1e-8, le=1e10)


class Protection(Protect):
    op: Literal["protect"]


class Leverage(Contract):
    op: Literal["leverage"]
    value: int = Field(ge=1, le=125)


class Cancel(Contract):
    op: Literal["cancel"]
    id: int = Field(gt=0)


class Replace(Contract):
    op: Literal["replace"]
    id: int = Field(gt=0)
    order: Order


class Alert(Contract):
    op: Literal["alert"]
    price: Price


Action = Annotated[
    Order | Reverse | Protection | Leverage | Cancel | Replace | Alert, Field(discriminator="op")
]


class Request(Contract):
    round: int = Field(ge=0)
    key: DatasetName
    actor: Actor
    model: Text | None = None
    reason: Text
    risk: Text

    @model_validator(mode="after")
    def identified(self):
        if self.actor == "model" and not self.model:
            raise ValueError("Specify the model identifier")
        return self


class Step(Request):
    inquiry: Inquiry | None = Field(None, exclude_if=lambda value: value is None)
    minutes: int = Field(ge=0, le=525600, strict=True)
    actions: list[Action] = Field(default_factory=list, max_length=32)
    window: int | None = Field(None, ge=2, le=500)
    interval: Literal[1, 3, 5, 15, 30, 60, 240] = 1

    @model_validator(mode="after")
    def observation_only(self):
        if self.minutes == 0 and (not self.inquiry or self.actions):
            raise ValueError("Zero minutes requires a read-only inquiry")
        return self


class Control(Request):
    action: Literal["pause", "resume", "cancel", "handover"]
    owner: Actor | None = None

    @model_validator(mode="after")
    def target(self):
        if (self.action == "handover") != (self.owner is not None):
            raise ValueError("Only handover takes a new owner")
        return self
