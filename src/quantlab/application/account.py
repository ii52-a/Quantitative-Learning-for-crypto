"""Long-only linear account for the next-open execution contract."""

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
    nominal: float = 0
    avg_price: float = 0
    opened: int = 0
    trades: list = field(default_factory=list)
    all_usdt: float = field(init=False)

    def __post_init__(self):
        self.all_usdt = float(self.initial)

    @property
    def status(self):
        return self.nominal > 0

    def enter(self, price, time):
        fraction = 1 / (1 + self.leverage * self.fee_rate)
        self.nominal = (fraction * self.all_usdt) * self.leverage
        self.avg_price = price
        self.opened = time
        fee = self.nominal * self.fee_rate
        self.all_usdt -= fee
        self.fees_total += fee

    def exit(self, symbol, price, time):
        fee = self.nominal / self.avg_price * price * self.fee_rate
        self.fees_total += fee
        cash = (price / self.avg_price - 1) * self.nominal - fee
        self.all_usdt += cash
        entry_fee = self.nominal * self.fee_rate
        pnl = cash - entry_fee
        self.total += 1
        self.win += int(pnl > 0)
        self.lose += int(pnl < 0)
        self.breakeven += int(pnl == 0)
        self.trades.append(
            dict(
                close_type="PositionChange.FULL",
                symbol=symbol,
                leverage=self.leverage,
                open=self.avg_price,
                close=price,
                open_time=self.opened,
                close_time=time,
                pnl=round(pnl, 6),
                pnl_percent=round(pnl * 100 / (self.nominal / self.leverage), 6),
                fee=round(entry_fee + fee, 6),
                balance=round(self.all_usdt, 6),
            )
        )
        self.nominal = 0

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
