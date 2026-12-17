"""P8. Immutable evaluation policy, optional research and citation inputs."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from quantlab.domain.market import Version

Feature = Literal["return_bps", "vol_bps", "atr_bps", "position", "efficiency", "volume_z"]
Horizon = Literal[15, 60, 240, 720, 1440]


class Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, str_strip_whitespace=True
    )


class Relay(Strict):
    policy: Literal["relay.v1"] = "relay.v1"
    models: tuple[str, ...] = Field(min_length=1, max_length=8)
    # Higher levels permit inspection, never require using a reference.
    access: Literal["plain", "facts", "analogues", "evidence", "research"] = "research"
    max_requests: int = Field(16, ge=0, le=100)
    max_candidates: int = Field(8, ge=1, le=16)
    primary_minutes: Horizon = 60
    max_output_tokens: int = Field(1024, ge=128, le=8192)
    token_budget: int = Field(100000, ge=128, le=100000000)
    min_edge_bps: float = Field(2, ge=0, le=1000)
    max_adverse_bps: float = Field(500, gt=0, le=10000)
    parent: str | None = Field(None, pattern=r"^[a-f0-9]{32}$")

    @model_validator(mode="after")
    def valid(self):
        if any(not m or len(m) > 160 for m in self.models):
            raise ValueError("Expected nonempty model identifiers")
        if self.token_budget < self.max_output_tokens:
            raise ValueError("Insufficient generation budget")
        return self


class Condition(Strict):
    feature: Feature
    comparison: Literal["ge", "lt"]
    value: float = Field(ge=-1e6, le=1e6)


class Probe(Strict):
    when: tuple[Condition, ...] = Field(min_length=1, max_length=4)
    side: Literal["long", "short"]
    horizon: Horizon

    @model_validator(mode="after")
    def bounds(self):
        if len({(x.feature, x.comparison) for x in self.when}) != len(self.when):
            raise ValueError("One lower and one upper bound per feature")
        for x in self.when:
            if x.comparison == "ge" and any(
                y.feature == x.feature and y.comparison == "lt" and y.value <= x.value
                for y in self.when
            ):
                raise ValueError("Empty condition range")
        return self


class Citation(Strict):
    id: Version
    stance: Literal["considered", "disagreed", "irrelevant"]


class Inquiry(Strict):
    # This selects the next observation. No implied position, score or action.
    show: Literal["facts", "analogues", "evidence", "both"] = "facts"
    probes: tuple[Probe, ...] = Field((), max_length=4)
    citations: tuple[Citation, ...] = Field((), max_length=8)
