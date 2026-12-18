"""Scenario-only isolated stress model. No exchange-specific margin tiers."""


def simulate(spec, frame, events, assumptions, *, tape=None, protection=None):
    maintenance = assumptions.margin.maintenance_rate
    penalty = assumptions.liquidation.penalty_bps / 10000
    funding = assumptions.funding.rate_bps / 10000
    cap = assumptions.liquidity.max_participation
    from quantlab.domain.experiments import IsolatedRisk

    from .directional import execute

    if assumptions.funding.interval_hours != 8:
        raise ValueError("P7 isolated funding uses UTC 8-hour intervals")
    risk = IsolatedRisk.model_validate(
        {
            **spec.risk.model_dump(),
            "maintenance": maintenance,
            "liquidation_fee": penalty,
            "funding": None,
            "funding_rate": funding,
            "participation": cap,
        }
    )
    result = execute(
        spec.model_copy(update={"risk": risk}), frame, events, tape=tape, protection=protection
    )
    m = result.isolated
    return dict(
        return_pct=result.return_pct,
        max_drawdown_pct=result.max_drawdown_pct,
        trades=result.trades,
        liquidations=m.liquidations,
        capped_entries=m.capped_orders,
        fees=result.fees,
        funding_paid=m.funding_paid,
        liquidation_penalties=m.liquidation_penalties,
        final=result.final,
    )
