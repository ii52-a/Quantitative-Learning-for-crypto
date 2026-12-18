"""Aggregate completed round trips for isolated accounts."""

from dataclasses import dataclass, field


def performance(initial, equity):
    """Equity includes costs and marked open positions. Percentage points, not ratios."""
    net = equity - initial
    return dict(
        initial=round(initial, 6),
        final=round(equity, 6),
        net_pnl=round(net, 6),
        return_pct=round(net * 100 / initial, 4) if initial else 0.0,
    )


@dataclass
class Account:
    initial: float
    leverage: int
    fee_rate: float
    total: int = 0
    win: int = 0
    lose: int = 0
    breakeven: int = 0
    fees_total: float = 0
    trades: list = field(default_factory=list)
    all_usdt: float = field(init=False)

    def __post_init__(self):
        self.all_usdt = float(self.initial)

    def summary(self, symbol, k_line, bars, stopped=False):
        net = self.all_usdt - self.initial
        fees = self.fees_total
        return {
            "symbol": symbol,
            "k_line": k_line,
            "bars": bars,
            **performance(self.initial, self.all_usdt),
            "gross_pnl": round(net + fees, 6),
            "fees": round(fees, 6),
            "trades": self.total,
            "win": self.win,
            "lose": self.lose,
            "breakeven": self.breakeven,
            "win_rate": round(self.win * 100 / self.total, 4) if self.total else 0.0,
            "avg_trade": round(net / self.total, 6) if self.total else 0.0,
            "stopped": stopped,
        }
