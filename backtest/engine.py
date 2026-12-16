"""
回测引擎模块

提供完整的回测功能
支持止损止盈、杠杆设置
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from core.config import BacktestConfig, RiskConfig
from core.constants import SignalType, PositionSide
from Strategy.base import BaseStrategy, Bar, Signal, Position, StrategyContext


@dataclass
class Trade:
    """交易记录"""

    trade_id: int
    timestamp: datetime
    symbol: str
    side: str
    quantity: float
    price: float
    commission: float
    pnl: float = 0.0
    reason: str = ""
    stop_loss: float | None = None
    take_profit: float | None = None


@dataclass
class CompletedTrade:
    """完成的交易对"""

    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    quantity: float
    pnl: float
    commission: float
    reason: str
    exit_type: str = "signal"
    leverage: int = 1
    side: str = "long"
    position_value: float = 0.0
    margin_used: float = 0.0


@dataclass
class BacktestResult:
    """回测结果"""

    trades: list[Trade] = field(default_factory=list)
    completed_trades: list[CompletedTrade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=pd.Series)
    drawdown_curve: pd.Series = field(default_factory=pd.Series)
    returns: pd.Series = field(default_factory=pd.Series)

    initial_capital: float = 0.0
    final_capital: float = 0.0
    total_return: float = 0.0
    total_return_pct: float = 0.0

    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0

    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0

    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0

    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0

    start_time: datetime | None = None
    end_time: datetime | None = None

    stop_loss_hits: int = 0
    take_profit_hits: int = 0
    liquidation_hits: int = 0
    leverage: int = 1

    symbol: str = ""
    interval: str = ""
    strategy_name: str = ""
    strategy_params: dict = field(default_factory=dict)
    commission_rate: float = 0.0004
    position_size: float = 0.1
    stop_loss_pct: float = 0.0
    take_profit_pct: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_capital": self.initial_capital,
            "final_capital": self.final_capital,
            "total_return": self.total_return,
            "total_return_pct": self.total_return_pct,
            "max_drawdown": self.max_drawdown,
            "max_drawdown_pct": self.max_drawdown_pct,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "win_rate": self.win_rate,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "calmar_ratio": self.calmar_ratio,
            "avg_win": self.avg_win,
            "avg_loss": self.avg_loss,
            "profit_factor": self.profit_factor,
            "start_time": str(self.start_time) if self.start_time else None,
            "end_time": str(self.end_time) if self.end_time else None,
            "stop_loss_hits": self.stop_loss_hits,
            "take_profit_hits": self.take_profit_hits,
            "liquidation_hits": self.liquidation_hits,
            "leverage": self.leverage,
            "symbol": self.symbol,
            "interval": self.interval,
            "strategy_name": self.strategy_name,
            "strategy_params": self.strategy_params,
            "commission_rate": self.commission_rate,
            "position_size": self.position_size,
            "stop_loss_pct": self.stop_loss_pct,
            "take_profit_pct": self.take_profit_pct,
        }


class BacktestEngine:
    """Compatibility ledger for the event-based desktop strategy protocol."""

    def __init__(self, strategy, config):
        self.strategy = strategy
        self.config = config
        self._reset()

    def _reset(self):
        c = self.config
        self._capital = c.initial_capital
        self._position = Position(PositionSide.EMPTY, 0, 0, None)
        self._entry_fees = self.fees = 0.0
        self.result = BacktestResult(
            strategy_name=self.strategy.name,
            strategy_params=self.strategy.get_parameters(),
            **{k: v for k, v in vars(c).items() if k in BacktestResult.__dataclass_fields__},
        )
        self.audit = None

    @property
    def margin(self):
        p = self._position
        return p.quantity * p.entry_price / self.config.leverage

    def _process_signal(self, signal, bar, timestamp, reason="signal"):
        c, p = self.config, self._position
        opening = signal.type.is_open()
        direction = 1 if signal.type.is_long() else -1
        side = PositionSide.LONG if direction == 1 else PositionSide.SHORT
        price = signal.price * (1 + (direction if opening else -direction) * c.slippage)
        gross = 0.0
        if opening:
            if p.is_open and (p.side != side or "add_position_pct" not in signal.extra):
                return
            if hasattr(self.strategy, "prepare_entry"):
                signal = self.strategy.prepare_entry(signal, price, c)
                if signal is None:
                    return
            fraction = signal.extra.get(
                "add_position_pct", signal.extra.get("position_pct", c.position_size)
            )
            margin = min(
                fraction * self._capital,
                (self._capital - self.margin) / (1 + c.leverage * c.commission_rate),
            )
            if margin < 1e-10:
                return
            qty = margin * c.leverage / price
            fee = price * qty * c.commission_rate
            avg = (p.quantity * p.entry_price + qty * price) / (p.quantity + qty)
            stop = signal.stop_loss or p.stop_loss
            target = signal.take_profit or p.take_profit
            if "initial_stop_distance" in signal.extra:
                stop = price - direction * signal.extra["initial_stop_distance"]
            if c.stop_loss_pct:
                level = avg * (1 - direction * c.stop_loss_pct / 100)
                if not stop or direction * (level - stop) > 0:
                    stop = level
            if c.take_profit_pct:
                level = avg * (1 + direction * c.take_profit_pct / 100)
                if not target or direction * (target - level) > 0:
                    target = level
            self._position = Position(
                side, qty + p.quantity, avg, p.entry_time or timestamp, stop, target
            )
            self._entry_fees += fee
        else:
            if not signal.type.is_close() or p.side != side:
                return
            qty = p.quantity
            fee = price * qty * c.commission_rate
            gross = direction * (price - p.entry_price) * qty
            self.result.completed_trades.append(
                CompletedTrade(
                    p.entry_time,
                    timestamp,
                    p.entry_price,
                    price,
                    qty,
                    gross - fee - self._entry_fees,
                    fee + self._entry_fees,
                    signal.reason,
                    reason,
                    c.leverage,
                    side.name.lower(),
                    qty * p.entry_price,
                    self.margin,
                )
            )
            self._entry_fees = 0.0
            self._position = Position(PositionSide.EMPTY, 0, 0, None)
        self._capital += gross - fee
        self.fees += fee
        trade = Trade(
            len(self.result.trades) + 1,
            timestamp,
            c.symbol,
            signal.type.name,
            qty,
            price,
            fee,
            gross - fee,
            signal.reason,
            self._position.stop_loss,
            self._position.take_profit,
        )
        self.result.trades.append(trade)
        if self.audit:
            self.audit.event("fill", fill=trade)

    def _protect(self, bar):
        p = self._position
        if not p.is_open:
            return
        long = p.side == PositionSide.LONG
        d = 1 if long else -1
        adverse, favorable = (bar.low, bar.high) if long else (bar.high, bar.low)
        liquidation = p.entry_price - d * self._capital / p.quantity
        reason = None
        # Conservative stop-first ordering when both levels are inside one bar.
        if p.stop_loss and d * (adverse - p.stop_loss) <= 0 and d * (p.stop_loss - liquidation) > 0:
            price = d * min(d * bar.open, d * p.stop_loss)
            reason = "stop_loss"
        elif d * (adverse - liquidation) <= 0:
            price = liquidation
            reason = "liquidation"
        elif p.take_profit and d * (favorable - p.take_profit) >= 0:
            price = p.take_profit
            reason = "take_profit"
        if reason:
            kind = SignalType.CLOSE_LONG if long else SignalType.CLOSE_SHORT
            self._process_signal(Signal(kind, price, reason=reason), bar, bar.timestamp, reason)
            key = reason + "_hits"
            setattr(self.result, key, getattr(self.result, key) + 1)

    def run(self, data, should_stop=None, progress_callback=None):
        from backtest.audit import AuditRun
        import numpy as np

        self._reset()
        c, r = self.config, self.result
        with AuditRun(
            "engine", dict(config=c, strategy=r.strategy_name, params=r.strategy_params)
        ) as self.audit:
            errors = c.validate()
            if errors:
                raise ValueError(", ".join(errors))
            if not data.empty:
                values = data[["open", "high", "low", "close"]].to_numpy(dtype=float)
                if (
                    not np.isfinite(values).all()
                    or (values <= 0).any()
                    or not data.index.is_monotonic_increasing
                    or not data.index.is_unique
                ):
                    raise ValueError("Invalid prices or timestamps")
            pending = None
            delayed = getattr(self.strategy, "execution_timing", None) == "next_bar_open"
            curve = []
            peak = self._capital
            for i, row in enumerate(data.itertuples(), 1):
                if should_stop and should_stop():
                    raise InterruptedError("回测已取消")
                bar = Bar(
                    row.Index,
                    row.open,
                    row.high,
                    row.low,
                    row.close,
                    getattr(row, "volume", 0),
                    c.symbol,
                    c.interval,
                )
                if pending:
                    from dataclasses import replace

                    self._process_signal(replace(pending, price=bar.open), bar, bar.timestamp)
                    pending = None
                self._protect(bar)
                context = StrategyContext(
                    c.symbol,
                    c.interval,
                    self._position,
                    self._capital + self._position.update_pnl(bar.close),
                    self._capital - self.margin,
                    bar.close,
                    bar.timestamp,
                    i,
                    {"execution_mode": "backtest"},
                )
                if i == 1:
                    self.strategy.initialize(context)
                signal = self.strategy.on_bar(bar, context).signal
                if signal:
                    if delayed:
                        pending = signal
                    else:
                        self._process_signal(signal, bar, bar.timestamp)
                value = self._capital + self._position.update_pnl(bar.close)
                curve.append((bar.timestamp, value))
                peak = max(peak, value)
                r.max_drawdown = max(r.max_drawdown, peak - value)
                r.max_drawdown_pct = max(r.max_drawdown_pct, 100 * (1 - value / peak))
                if progress_callback and (
                    i == 1 or i == len(data) or i % max(1, len(data) // 100) == 0
                ):
                    progress_callback(
                        dict(
                            current=i,
                            total=len(data),
                            timestamp=bar.timestamp,
                            equity=value,
                            fees=self.fees,
                            drawdown=r.max_drawdown_pct,
                            position=self._position.side.name,
                            trades=len(r.completed_trades),
                            curve=curve[:: max(1, len(curve) // 1000)]
                            + ([curve[-1]] if len(curve) > 1999 else []),
                        )
                    )
            r.final_capital = curve[-1][1] if curve else c.initial_capital
            r.total_return = r.final_capital - c.initial_capital
            r.total_return_pct = r.total_return * 100 / c.initial_capital
            if curve:
                r.start_time, r.end_time = data.index[0], data.index[-1]
                r.equity_curve = pd.Series([v for _, v in curve], index=data.index)
                r.drawdown_curve = (
                    r.equity_curve / r.equity_curve.cummax().clip(lower=c.initial_capital) - 1
                ) * 100
                r.returns = r.equity_curve.pct_change().dropna()
                if len(r.returns) > 1 and r.returns.std() > 0:
                    annual = 365.25 * 86400 / data.index.to_series().diff().median().total_seconds()
                    r.sharpe_ratio = r.returns.mean() / r.returns.std() * annual**0.5
                    downside = r.returns[r.returns < 0]
                    if len(downside) > 1 and downside.std():
                        r.sortino_ratio = r.returns.mean() / downside.std() * annual**0.5
            r.total_trades = len(r.completed_trades)
            wins = [t.pnl for t in r.completed_trades if t.pnl > 0]
            losses = [t.pnl for t in r.completed_trades if t.pnl < 0]
            r.winning_trades, r.losing_trades = len(wins), len(losses)
            r.win_rate = 100 * len(wins) / max(1, r.total_trades)
            r.avg_win = sum(wins) / max(1, len(wins))
            r.avg_loss = sum(losses) / max(1, len(losses))
            r.profit_factor = sum(wins) / -sum(losses) if losses else 0
            self.audit.event("result", result=r.to_dict(), total_commission=self.fees)
            return r
