"""Directional decision masks with minute fills through the P7 isolated account."""

import numpy as np
from numba import njit

from quantlab.application import paper
from quantlab.application.account import Account
from quantlab.data.bars import MINUTE
from quantlab.domain.experiments import MarketSummary
from quantlab.domain.simulation import Order, Reverse, Simulation

DIRECTIONS = ("long", "short", "both", "reverse")
COLUMNS = ("entry", "exit", "short_entry", "short_exit")


def masks(direction, signals, xp=np):
    empty = xp.zeros_like(next(iter(signals.values())))
    return xp.column_stack(
        [signals.get(k, empty) for k in COLUMNS]
        + [xp.full(empty.shape, DIRECTIONS.index(direction), dtype=xp.int8)]
    ).astype(xp.int8)


class Minutes:
    """Load once per evaluator, including no bars past the end of this evaluation."""

    def __init__(self, snapshot, frame):
        self.start = frame["open_time"][0]
        end = frame["available_at"][-1]
        data = snapshot.read("1m", self.start, end)
        times = data["open_time"].to_numpy()
        if (
            not len(data)
            or times[0] != self.start
            or len(data) * MINUTE != end - self.start
            or np.any(np.diff(times) != MINUTE)
            or np.any(data["available_at"].to_numpy() != times + MINUTE)
        ):
            raise ValueError("Isolated execution requires continuous on-time 1m candles")
        self.data = data.select("open", "high", "low", "close", "volume").to_numpy(order="c")
        starts = (frame["open_time"].to_numpy() - self.start) // MINUTE
        stops = (frame["available_at"].to_numpy() - self.start) // MINUTE
        if not np.array_equal(self.data[starts, 0], frame["open"].to_numpy()) or not np.array_equal(
            self.data[stops - 1, 3], frame["close"].to_numpy()
        ):
            raise ValueError("Decision and minute candles disagree")

    def row(self, i):
        o, h, low, close, v = self.data[i].tolist()
        t = self.start + i * MINUTE
        return dict(
            open_time=t, available_at=t + MINUTE, open=o, high=h, low=low, close=close, volume=v
        )


@njit(cache=True)
def quiet(
    data, i, end, stamp, funding, qty, cash, entry, peak, dd, liquidation, floor, drawdown, limit
):
    """Skip only minutes provably free of events. Peak before trough is P7's adverse tie-break."""
    while i < end:
        if funding and (stamp + i * 60000) % 28800000 == 0:
            break
        high, low = data[i, 1], data[i, 2]
        best, worst = (high, low) if qty > 0 else (low, high)
        new_peak = max(peak, cash + qty * (best - entry))
        trough = cash + qty * (worst - entry)
        if (
            qty * (worst - liquidation) <= 0
            or abs(qty) * high >= limit
            or trough <= max(floor, new_peak * (1 - drawdown)) + 1e-9
        ):
            break
        peak = new_peak
        dd = max(dd, 100 * (1 - trough / peak))
        i += 1
    return i, peak, dd


def settings(spec, frame):
    risk = spec.risk
    risk.check(spec)
    if risk.funding:
        risk.funding.check(frame["open_time"][0], frame["available_at"][-1], spec.symbol)
    return Simulation(
        dataset="evaluation",
        version="0" * 64,
        start=frame["open_time"][0],
        end=frame["available_at"][-1],
        initial=spec.initial_usdt,
        max_leverage=spec.leverage,
        maker=spec.fee_rate,
        taker=spec.fee_rate,
        slippage_bps=spec.slippage_bps,
        **risk.model_dump(exclude={"allocation"}),
    )


def decision(c, s, signal, allocation):
    buy, sell, short, cover, mode = signal[:5]
    # Own exit vetoes entry. Conflicting independent entries cannot pick a side.
    long_ok = buy and not sell
    short_ok = short and not cover
    target = int(long_ok) - int(short_ok)
    q = s["qty"]
    reverse = mode == 3 and q * target < 0
    close = sell if q > 0 else cover
    if q and not reverse:
        if close:
            return Order(op="order", side="sell" if q > 0 else "buy", qty=abs(q), reduce_only=True)
        return
    if not target:
        return
    equity = paper.account(c, s)["equity"]
    notional = min(c.max_notional, allocation * equity / (1 / s["leverage"] + c.taker))
    size = min(1e10, notional / s["price"])
    if c.filters:
        size = c.filters.quantity(size)
    if size < 1e-8:
        return
    if reverse:
        return Reverse(op="reverse", qty=size)
    return Order(op="order", side="buy" if target > 0 else "sell", qty=size)


class Ledger:
    """Round trips include partial reductions, funding and both legs of a reversal."""

    def __init__(self, spec):
        self.spec = spec
        self.account = Account(spec.initial_usdt, spec.leverage, spec.fee_rate)
        self.qty = 0.0
        self.count = {"long": 0, "short": 0}
        self.net = {"long": 0.0, "short": 0.0}
        self.limited = 0
        self.pnls = []

    def record(self, e):
        if e["event"] == "funding":
            self.pnl -= e["cost"]
            return
        if e["event"] == "rejected" and e["reason"] == "Unfilled market remainder":
            self.limited += 1
        if e["event"] != "fill":
            return
        if e["reason"] == "entry":
            self.qty = e["qty"]
            self.entry = e["price"]
            self.size = abs(self.qty)
            self.opened = e["minute"]
            self.side = "long" if self.qty > 0 else "short"
            self.pnl = -e["fee"]
            self.fees = e["fee"]
            self.proceeds = 0.0
            return
        self.proceeds += abs(e["qty"]) * e["price"]
        self.pnl += e["pnl"] - e["fee"] - e["penalty"] + e["isolated_credit"]
        self.fees += e["fee"]
        self.qty += e["qty"]
        if abs(self.qty) >= paper.EPS:
            return
        self.pnls.append(self.pnl)
        a = self.account
        a.all_usdt += self.pnl
        a.total += 1
        a.win += int(self.pnl > 0)
        a.lose += int(self.pnl < 0)
        a.breakeven += int(self.pnl == 0)
        self.count[self.side] += 1
        self.net[self.side] += self.pnl
        margin = self.size * self.entry / self.spec.leverage
        a.trades.append(
            dict(
                symbol=self.spec.symbol,
                leverage=self.spec.leverage,
                side=self.side,
                open_time=self.opened,
                open=self.entry,
                close_time=e["minute"] + (MINUTE - 1 if e["reason"] == "end" else 0),
                close=self.proceeds / self.size,
                close_type=e["reason"],
                qty=self.size,
                fee=round(self.fees, 6),
                pnl=round(self.pnl, 6),
                pnl_percent=round(self.pnl * 100 / margin, 6),
                balance=round(a.all_usdt, 6),
            )
        )


def tighten(c, s, rule):
    """Ratchet only at decision closes. No access to the next opening price."""
    side = 1 if s["qty"] > 0 else -1
    price = s["price"]
    levels = []
    if rule.trail:
        levels.append(price * (1 - side * rule.trail / 100))
    if rule.breakeven and side * (price / s["entry"] - 1) * 100 >= rule.breakeven:
        levels.append(s["entry"])
    for level in levels:
        if c.filters:
            if level < c.filters.tick:
                continue
            level = c.filters.price(level, -side)
        if not s["stop"] or side * (level - s["stop"]) > 0:
            s["stop"] = level


def execute(
    spec, frame, events, *, tape=None, trace=None, fast=True, protection=None, with_metrics=False
):
    """No intra-candle decisions. Submit once at the previous completed close."""
    c = settings(spec, frame)
    if tape is None:
        raise ValueError("Minute tape required for isolated execution")
    allocation = spec.risk.allocation
    s = paper.opening(c, frame["open"][0])
    s["leverage"] = spec.leverage
    ledger = Ledger(spec)
    n = len(frame)
    ends = (frame["available_at"].to_numpy() - tape.start) // MINUTE
    i = (c.start - tape.start) // MINUTE
    equity = np.empty(n)
    dd = np.empty(n)
    orders = np.zeros(n, dtype=np.int8)
    fills = []
    deferred = None
    entered = ready = 0
    for k, stop in enumerate(ends.tolist()):
        if k and s["status"] == "active":
            signal = events[k - 1]
            # Only carry the previous close's coincident opposite entry once.
            # Require the position to be flat and no new signal at this close.
            if deferred is not None and not s["qty"] and not signal[:4].any():
                signal = deferred
            deferred = None
            action = decision(c, s, signal, allocation)
            if protection:
                if s["qty"]:
                    tighten(c, s, protection)
                    if (protection.hold and k - entered >= protection.hold) or (
                        protection.cooldown and isinstance(action, Reverse)
                    ):
                        action = Order(
                            op="order",
                            side="sell" if s["qty"] > 0 else "buy",
                            qty=abs(s["qty"]),
                            reduce_only=True,
                        )
                elif k < ready:
                    action = None
                scale = signal[5] if protection.atr_period else 1
                s.update(
                    relative=not protection.atr_period,
                    distances=(protection.stop * scale, protection.take * scale),
                )
            if action:
                try:
                    paper.submit(c, s, action)
                except ValueError:
                    s["metrics"]["rejections"] += 1
                else:
                    if signal[4] == 2 and isinstance(action, Order) and action.reduce_only:
                        deferred = signal
                    if isinstance(action, Reverse):
                        orders[k - 1] = -3 if s["qty"] > 0 else 3
                    else:
                        orders[k - 1] = (1 if action.side == "buy" else -1) * (
                            2 if action.reduce_only else 1
                        )
        skip_until = stop - int(k == n - 1)
        while i < stop and s["status"] == "active":
            if (
                fast
                and not s["stop"]
                and not s["take"]
                and not c.funding
                and not s["orders"]
                and i < skip_until
            ):
                m = s["metrics"]
                if s["qty"]:
                    j, s["peak"], m["max_drawdown_pct"] = quiet(
                        tape.data,
                        i,
                        skip_until,
                        tape.start,
                        c.funding_rate,
                        s["qty"],
                        s["cash"],
                        s["entry"],
                        s["peak"],
                        m["max_drawdown_pct"],
                        paper.liquidation(c, s),
                        c.initial * (1 - c.max_loss),
                        c.max_drawdown,
                        c.max_notional,
                    )
                    m["held"] += j - i
                else:
                    j = skip_until
                if j > i:
                    m["bars"] += j - i
                    i = j
                    s["price"] = float(tape.data[i - 1, 3])
                    s["clock"] = tape.start + i * MINUTE
                    if i == stop:
                        break
            s["events"] = []
            s = paper.advance(c, s, tape.row(i))
            for e in s["events"]:
                ledger.record(e)
                if protection and e["event"] == "fill":
                    if e["reason"] == "entry":
                        entered = k
                    elif not ledger.qty:
                        ready = k + 1 + protection.cooldown
                if trace is not None and e["event"] == "fill":
                    fills.append(e)
            i += 1
        equity[k] = paper.account(c, s)["equity"]
        dd[k] = 100 * (1 - equity[k] / s["peak"])
    m = s["metrics"]
    a = ledger.account
    a.all_usdt = s["cash"]
    a.fees_total = m["maker"] + m["taker"]
    base = a.summary(spec.symbol, spec.interval, n)
    base["gross_pnl"] = round(
        s["cash"] - c.initial + a.fees_total + m["funding"] + m["penalties"], 6
    )
    if trace is not None:
        trace.update(
            trades=a.trades, fills=fills, equity=equity, drawdown=dd, events=orders, frame=frame
        )
    if with_metrics:
        from .scoring import analytics

        base["analytics"] = analytics(c.initial, equity, ledger.pnls, spec.interval)
    return MarketSummary(
        **base,
        max_drawdown_pct=round(m["max_drawdown_pct"], 6),
        exposure_pct=round(100 * m["held"] / ((c.end - c.start) // MINUTE), 6),
        forced_exit=m["forced_exit"] or s["status"] == "liquidated",
        isolated=dict(
            direction=DIRECTIONS[int(events[0, 4])],
            long_trades=ledger.count["long"],
            short_trades=ledger.count["short"],
            long_net=round(ledger.net["long"], 6),
            short_net=round(ledger.net["short"], 6),
            funding_paid=round(m["funding"], 6),
            liquidation_penalties=round(m["penalties"], 6),
            liquidations=int(s["status"] == "liquidated"),
            rejections=m["rejections"],
            fills=m["fills"],
            capped_orders=ledger.limited,
            status=s["status"],
        ),
    )
