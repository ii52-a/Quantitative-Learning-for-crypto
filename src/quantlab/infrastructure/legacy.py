"""The only runtime bridge from QuantLab experiments to the old strategy."""

from collections.abc import Callable

from quantlab.domain.experiments import Execution, Summary
from quantlab.domain.market import MarketInput


def prepare(bars: int) -> Callable[[Execution], Summary]:
    from benchmarks.market import WARMUP, synthetic_bars

    raw = synthetic_bars(bars + WARMUP)

    return runner(raw, bars)


def prepare_market(root, market: MarketInput, bars: int):
    import pandas as pd

    from quantlab.data.service import resolve, window

    snapshot = resolve(root, market, bars, warmup=300)
    frame = window(snapshot, market.interval, bars, 300, market.start)
    info = dict(
        dataset=snapshot.meta["dataset"],
        source=snapshot.meta["source"],
        dataset_version=snapshot.version,
        symbol=snapshot.meta["symbol"],
        interval=market.interval,
        synthetic=snapshot.meta["synthetic"],
        start=frame["open_time"][300],
        end_exclusive=frame["close_time"][-1] + 1,
    )
    names = ("open_time", "open", "high", "low", "close", "volume", "close_time")
    raw = pd.DataFrame({name: frame[name].to_numpy() for name in names})
    raw.index = pd.to_datetime(raw.pop("open_time"), unit="ms", utc=True)
    raw.index.name = "timestamp"
    raw["close_time"] = pd.to_datetime(raw["close_time"], unit="ms", utc=True)
    return runner(raw, bars), info


def runner(raw, bars: int):
    from Strategy.CTA.CTA_MACD_CORE import BaseMacd
    from Strategy.CTA.cta_macd_strategy import StrategyMacd

    def simulate(spec: Execution) -> Summary:
        if len(raw) != spec.bars + spec.warmup:
            raise ValueError("Incompatible market window")
        strategy = StrategyMacd(
            spec.symbol,
            spec.interval,
            number=bars,
            usdt=spec.initial_usdt,
            leverage=spec.leverage,
            fee_rate=spec.fee_rate,
            core=BaseMacd(**spec.params.model_dump()),
            raw=raw,
            legacy=True,
        )
        return Summary.model_validate(strategy.main())

    return simulate
