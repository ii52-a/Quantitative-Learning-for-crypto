"""Common UTC time, interval names and version selectors."""

from datetime import UTC, datetime, timedelta
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

SOURCES = ("binance", "okx", "bitget")

INTERVALS = (
    "1m",
    "3m",
    "5m",
    "15m",
    "30m",
    "1h",
    "2h",
    "4h",
    "6h",
    "8h",
    "12h",
    "1d",
    "3d",
    "1w",
    "1mo",
)


def timestamp(value: str | None) -> int | None:
    if value is None:
        return None
    if value.isdigit():
        return int(value)
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return (dt - datetime(1970, 1, 1, tzinfo=UTC)) // timedelta(milliseconds=1)


def interval(value: str) -> str:
    value = {"1W": "1w", "1ME": "1mo"}.get(
        value, value.removesuffix("in") if value.endswith("min") else value
    )
    if value not in INTERVALS:
        raise ValueError(f"Unsupported interval {value!r}. Choose from {INTERVALS}")
    return value


DatasetName = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")]
Version = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]


class MarketInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    dataset: DatasetName
    symbol: str | None = Field(default=None, pattern=r"^[A-Z0-9_]{2,32}$")
    interval: str = "1m"
    version: Version | None = None
    start: str | int | None = None

    @field_validator("interval")
    @classmethod
    def canonical(cls, value):
        return interval(value)

    @field_validator("start")
    @classmethod
    def parse(cls, value):
        if isinstance(value, str):
            return timestamp(value)
        return value
