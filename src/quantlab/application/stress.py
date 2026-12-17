"""Scenario-only isolated long stress model. No exchange-specific margin tiers."""


def simulate(spec, frame, events, assumptions):
    maintenance = assumptions.margin.maintenance_rate
    penalty = assumptions.liquidation.penalty_bps / 10000
    funding = assumptions.funding.rate_bps / 10000
    period = assumptions.funding.interval_hours * 3600000
    cap = assumptions.liquidity.max_participation
    slip = spec.slippage_bps / 10000
    if spec.leverage * maintenance >= 1:
        raise ValueError("Initial margin must exceed the maintenance margin")
    if ((frame["open_time"] // period) != (frame["close_time"] // period)).any():
        raise ValueError("Use bars aligned with funding boundaries")
    balance = peak = float(spec.initial_usdt)
    fees = paid = penalties = drawdown = qty = margin = entry = charges = 0.0
    trades = liquidations = limited = 0
    previous_volume = 0.0

    def close(price, liquidated=False):
        nonlocal balance, fees, penalties, qty, trades, liquidations
        charge = price * qty * spec.fee_rate
        fine = price * qty * penalty if liquidated else 0.0
        fees += charge
        penalties += fine
        # Loss beyond the isolated collateral is not charged to idle cash.
        balance += max(-margin + charges, qty * (price - entry) - charge - fine)
        qty = 0.0
        trades += 1
        liquidations += int(liquidated)

    for i, (stamp, op, low, last, volume) in enumerate(
        frame.select("open_time", "open", "low", "close", "volume").iter_rows()
    ):
        intent = events[i - 1] if i else 0
        if qty and stamp % period == 0:
            debit = qty * op * funding
            balance -= debit
            charges += debit
            paid += debit
        if qty and op * qty * (1 - maintenance) <= qty * entry - margin + charges:
            close(op * (1 - slip), True)
        elif qty and intent < 0:
            close(op * (1 - slip))
        elif not qty and intent > 0 and balance > 0:
            entry = op * (1 + slip)
            target = balance / (1 / spec.leverage + spec.fee_rate) / entry
            qty = min(target, previous_volume * cap)
            limited += int(qty < target)
            margin = qty * entry / spec.leverage
            charges = 0.0
            cost = qty * entry * spec.fee_rate
            balance -= cost
            fees += cost
        if qty:
            trigger = (qty * entry - margin + charges) / (qty * (1 - maintenance))
            if low <= trigger:
                close(trigger * (1 - slip), True)
            elif i == len(frame) - 1:
                close(last * (1 - slip))
        value = balance + qty * (last - entry)
        peak = max(peak, value)
        drawdown = max(drawdown, 1 - value / peak)
        previous_volume = volume
    return dict(
        return_pct=round((balance / spec.initial_usdt - 1) * 100, 6),
        max_drawdown_pct=round(100 * drawdown, 6),
        trades=trades,
        liquidations=liquidations,
        capped_entries=limited,
        fees=round(fees, 6),
        funding_paid=round(paid, 6),
        liquidation_penalties=round(penalties, 6),
        final=round(balance, 6),
    )
