"""Specialized long-only path for the P3 next-open contract.

Keep the account summary and operation order of Account. Skip allocating
strategy, position and log objects for every fill during parameter searches.
"""

import numpy as np

from quantlab.domain.experiments import MarketSummary


def match(spec, frame, events, *, trace=None, tape=None):
    if events.ndim == 2:
        from . import directional

        return directional.execute(spec, frame, events, trace=trace, tape=tape, fast=True)
    from .account import Account

    account = Account(spec.initial_usdt, spec.leverage, spec.fee_rate)
    opens = frame["open"].to_numpy()
    closes = frame["close"].to_numpy()
    n = len(frame)
    slip = spec.slippage_bps / 10000
    rate = spec.fee_rate
    size = 1 / (1 + spec.leverage * rate)
    # Collapse repeated directions, including those separated by neutral bars.
    idx = np.flatnonzero(events[:-1])
    changes = idx[np.diff(events[idx], prepend=-1) != 0] + 1
    balance = float(spec.initial_usdt)
    equity = np.empty(n + 1)
    equity[0] = balance
    held = last = 0
    forced = False
    if trace is not None:
        times = frame["open_time"].to_numpy()
    for i in range(0, len(changes), 2):
        if balance <= 0:
            break
        start = int(changes[i])
        forced = i + 1 == len(changes)
        end = n if forced else int(changes[i + 1])
        buy = float(opens[start]) * (1 + slip)
        sell = float(closes[-1] if forced else opens[end]) * (1 - slip)
        nominal = (size * balance) * spec.leverage
        entry_fee = nominal * rate
        exit_fee = nominal / buy * sell * rate
        equity[last + 1 : start + 1] = balance
        balance -= entry_fee
        equity[start + 1 : end + 1] = balance + (closes[start:end] / buy - 1) * nominal
        cash = (sell / buy - 1) * nominal - exit_fee
        balance += cash
        pnl = cash - entry_fee
        account.fees_total += entry_fee
        account.fees_total += exit_fee
        account.total += 1
        account.win += int(pnl > 0)
        account.lose += int(pnl < 0)
        account.breakeven += int(pnl == 0)
        held += end - start
        last = end
        if trace is not None:
            margin = nominal / spec.leverage
            account.trades.append(
                dict(
                    close_type="PositionChange.FULL",
                    symbol=spec.symbol,
                    leverage=spec.leverage,
                    open=buy,
                    close=sell,
                    open_time=int(times[start]),
                    close_time=frame["close_time"][-1] if forced else int(times[end]),
                    pnl=round(pnl, 6),
                    pnl_percent=round(pnl * 100 / margin if margin else 0, 6),
                    fee=round(entry_fee + exit_fee, 6),
                    balance=round(balance, 6),
                )
            )
    equity[last + 1 :] = balance
    equity[-1] = balance
    account.all_usdt = balance
    drawdown = 1 - equity / np.maximum.accumulate(equity)
    if trace is not None:
        trace.update(
            trades=account.trades,
            equity=equity[1:],
            drawdown=drawdown[1:] * 100,
            events=events,
            frame=frame,
        )
    return MarketSummary(
        **account.summary(spec.symbol, spec.interval, n),
        max_drawdown_pct=round(float(drawdown.max()) * 100, 6),
        exposure_pct=round(held * 100 / n, 6),
        forced_exit=forced,
    )
