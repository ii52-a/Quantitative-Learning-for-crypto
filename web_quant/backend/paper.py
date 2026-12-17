"""Local paper playback. Never initializes an exchange client or reads credentials."""

import queue

import pandas as pd

from backtest.engine import BacktestEngine
from benchmarks.market import synthetic_bars
from core.config import BacktestConfig
from Strategy.templates import get_strategy


def simulate(spec, emit, stop, commands):
    settings = {
        key: value for key, value in spec.items() if key in BacktestConfig.__dataclass_fields__
    }
    config = BacktestConfig(**settings)
    engine = BacktestEngine(get_strategy(spec["strategy"], spec["strategy_params"]), config)
    state = dict(
        connected=True,
        running=False,
        mode="TEST",
        synthetic=True,
        symbol=config.symbol,
        strategy=spec["strategy"],
        stats=dict(balance=config.initial_capital, unrealized_pnl=0),
        positions=[],
        orders=[],
        indicators={},
        reason="本地合成行情回放",
        trades=[],
        equity=[],
        ticker={},
    )
    emit("live", state)
    interval = config.interval.replace("min", "m")
    freq = config.interval if not interval.endswith("m") else interval[:-1] + "min"
    frame = synthetic_bars(1000)
    frame.index = pd.date_range("2025-01-01", periods=len(frame), freq=freq, tz="UTC")
    try:
        while not stop.is_set():
            try:
                action = commands.get(timeout=0.2)["action"]
                if action in ("start", "stop"):
                    state["running"] = action == "start"
                emit("live", state)
            except queue.Empty:
                if not state["running"]:
                    continue

                def update(snapshot):
                    if stop.is_set():
                        raise InterruptedError("模拟已结束")
                    state["stats"].update(balance=snapshot["equity"], fees=snapshot["fees"])
                    state["equity"] = [
                        dict(time=int(t.timestamp()), value=v) for t, v in snapshot["curve"]
                    ]
                    state["trades"] = engine.result.completed_trades[-100:]
                    emit("live", state)
                    while not stop.is_set():
                        try:
                            command = commands.get(timeout=0.2)["action"]
                            if command == "stop":
                                state["running"] = False
                                emit("live", state)
                            elif command == "start":
                                state["running"] = True
                        except queue.Empty:
                            if state["running"]:
                                break

                engine.run(frame, should_stop=stop.is_set, progress_callback=update)
                state["running"] = False
                emit("live", state)
    finally:
        emit("live", {**state, "connected": False, "running": False})
