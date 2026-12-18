"""Forward-only research ledger. Never translates an estimate into an order."""

import numpy as np

from quantlab.application.context import NAMES, applies, features, prefix, record
from quantlab.data.bars import MINUTE
from quantlab.infrastructure.simulation import digest, encode

DAY = 1440 * MINUTE
DEVELOPMENT = 40
VALIDATION = 200
BLOCK = 10
EXPIRY = 30 * DAY


def definition(c, p):
    when = sorted([x.model_dump() for x in p.when], key=encode)
    for x in when:
        if not x["value"]:
            x["value"] = 0.0
    return dict(
        when=when,
        side=p.side,
        horizon=p.horizon,
        baseline="flat",
        objective="unit_market_net_bps.v1",
        policy=c.relay.policy,
        taker=c.taker,
        slippage_bps=c.slippage_bps,
        funding_rate=c.funding_rate,
        **({"funding_hash": digest(c.funding.model_dump())} if c.funding else {}),
    )


def register(c, ledger, probes, now):
    if not probes:
        return
    if c.relay.access != "research" or ledger["requests"] >= c.relay.max_requests:
        raise ValueError("Research disabled or budget exhausted")
    ledger["requests"] += 1
    for p in probes:
        spec = definition(c, p)
        key = digest(spec)
        if key in ledger["studies"]:
            continue
        if len(ledger["studies"]) >= c.relay.max_candidates:
            raise ValueError("Candidate budget exhausted")
        ledger["studies"][key] = dict(
            spec=spec,
            registered=now,
            next_at=now + 61 * MINUTE,
            n=0,
            blocks=[],
            regimes={},
            worst_bps=0.0,
            grade="L1",
            reason="pending",
            sample_hash=digest([]),
        )


def estimate(blocks, policy):
    # Fixed-seed paired chronological block bootstrap. Correct for every available
    # candidate slot and two precommitted validation looks, including unused slots.
    x = np.asarray(blocks)
    rng = np.random.default_rng(812)
    draws = rng.integers(0, len(x), (20000, len(x)))
    means = x[draws].mean(axis=1)
    alpha = 0.05 / (policy.max_candidates * 2)
    lower = np.quantile(means, alpha, axis=0, method="lower")
    # A conservative lag-one design effect on chronological block means.
    centered = x[:, 0] - x[:, 0].mean()
    variance = float(centered @ centered)
    rho = max(0.0, float(centered[1:] @ centered[:-1]) / variance) if variance > 1e-16 else 0.0
    return dict(
        effective_n=int(len(x) * BLOCK * (1 - rho) / (1 + rho)),
        n=len(x) * BLOCK,
        blocks=len(x),
        mean_bps=float(x[:, 0].mean()),
        stress_bps=float(x[:, 1].mean()),
        lower_bps=float(lower[0]),
        stress_lower_bps=float(lower[1]),
        alpha=alpha,
        positive_fraction=float((x[:, 0] > 0).mean()),
    )


def evaluate(study, policy, at):
    n = study["n"]
    if n == DEVELOPMENT:
        study.update(grade="L2", reason="validation_pending")
    if n not in (DEVELOPMENT + VALIDATION, DEVELOPMENT + VALIDATION * 2):
        return
    metrics = estimate(study["blocks"][-VALIDATION // BLOCK :], policy)
    study.setdefault("tests", []).append(dict(completed=at, **metrics))
    if (
        metrics["effective_n"] < 200
        or metrics["lower_bps"] <= policy.min_edge_bps
        or metrics["stress_lower_bps"] <= 0
        or metrics["positive_fraction"] < 0.7
    ):
        study.update(grade="L5", reason="failed_validation")
    else:
        diversified = (
            sum(v["n"] >= 40 and v["stress_sum"] > 0 for v in study["regimes"].values()) >= 2
        )
        level = "L4" if n == DEVELOPMENT + 2 * VALIDATION and diversified else "L3"
        study.update(grade=level, reason="verified", available=at, expires=at + EXPIRY)


def sample(study, policy, t, at, net, stress, adverse, vol_bps):
    study["sample_hash"] = digest([study["sample_hash"], t, net, stress, adverse])
    study["worst_bps"] = max(study["worst_bps"], adverse)
    study["n"] += 1
    if study["worst_bps"] > policy.max_adverse_bps:
        study.update(grade="L5", reason="adverse_excursion")
        return
    if DEVELOPMENT < study["n"] <= DEVELOPMENT + 2 * VALIDATION:
        regime = "quiet" if vol_bps < 5 else ("normal" if vol_bps < 15 else "volatile")
        group = study["regimes"].setdefault(regime, dict(n=0, stress_sum=0.0))
        group["n"] += 1
        group["stress_sum"] += stress
    if (study["n"] - 1) % BLOCK == 0:
        study["blocks"].append([0.0, 0.0])
    pair = study["blocks"][-1]
    pair[0] += net / BLOCK
    pair[1] += stress / BLOCK
    evaluate(study, policy, at)
    if study["n"] > DEVELOPMENT + VALIDATION and study["n"] % BLOCK == 0:
        if pair[1] <= 0 and study["blocks"][-2][1] <= 0:
            study.update(grade="L5", reason="two_adverse_blocks")
        # Keep the limited validation archive and two rolling monitoring blocks.
        if len(study["blocks"]) > (DEVELOPMENT + 2 * VALIDATION) // BLOCK + 2:
            study["blocks"].pop(-3)


def measure(f, j, spec, history=None):
    # One unit, next open to horizon close, unlevered price benchmark only.
    rows = f.slice(j, spec["horizon"])
    entry, close = rows["open"][0], rows["close"][-1]
    sign = 1 if spec["side"] == "long" else -1
    funding = (
        sum(
            price
            for t, price in zip(rows["open"], rows["open_time"], strict=True)
            if t % 28800000 == 0 and t != rows["open_time"][0]
        )
        * sign
        * spec["funding_rate"]
    )
    if history:
        funding = sign * sum(
            p.mark * p.rate for t in rows["open_time"][1:] if (p := history.point(t))
        )
    worst = rows["low"].min() if sign == 1 else rows["high"].max()
    adverse = max(0.0, sign * (entry - worst) / entry * 10000)

    def net(mult):
        slip = mult * spec["slippage_bps"] / 10000
        a, b = entry * (1 + sign * slip), close * (1 - sign * slip)
        return 10000 * (sign * (b - a) - (a + b) * mult * spec["taker"] - funding) / entry

    return net(1), net(2), adverse


def update(snap, c, study, now):
    spec = study["spec"]
    horizon = spec["horizon"]
    # One minute of simulated processing latency after the outcome. The next
    # observation uses a fresh 61-bar window after a 15-minute embargo.
    stride = (horizon + 61 + 15) * MINUTE
    first = study["next_at"]
    count = (now - first - (horizon + 1) * MINUTE) // stride + 1
    if count > 0:
        start = first - 61 * MINUTE
        f = prefix(snap, start, now)
        indices = 61 + np.arange(count) * (stride // MINUTE)
        vectors = features(f, indices)
        for j, vector in zip(indices.tolist(), vectors, strict=True):
            t = start + j * MINUTE
            at = t + (horizon + 1) * MINUTE
            if study.get("expires", now + 1) <= at:
                study.update(grade="L5", reason="expired")
                break
            study["next_at"] = t + stride
            point = dict(zip(NAMES, vector.tolist(), strict=True))
            if not applies(spec["when"], point):
                continue
            sample(study, c.relay, t, at, *measure(f, j, spec, c.funding), point["vol_bps"])
            if study["grade"] == "L5":
                break
    if study["grade"] != "L5" and study.get("expires", now + 1) <= now:
        study.update(grade="L5", reason="expired")


def references(ledger, point, now):
    groups = {}
    for key, item in sorted(ledger["studies"].items()):
        spec = item["spec"]
        if (
            item["grade"] not in ("L3", "L4")
            or not item["available"] <= now < item["expires"]
            or not applies(spec["when"], point)
        ):
            continue
        family = tuple(sorted({x["feature"] for x in spec["when"]}))
        groups.setdefault(family, []).append((key, item))
    cards = []
    for family, candidates in sorted(groups.items()):
        # Opposing observations cannot silently compete for a single winning slot.
        if len({x["spec"]["side"] for _, x in candidates}) > 1:
            card = record(
                conflict=True,
                features=list(family),
                tests=[key for key, _ in candidates],
                as_of=now,
            )
        else:
            key, x = min(candidates, key=lambda p: (-p[1]["available"], p[0]))
            card = record(
                test=key,
                grade=x["grade"],
                spec=x["spec"],
                registered=x["registered"],
                expires=x["expires"],
                worst_bps=x["worst_bps"],
                validation=x["tests"],
            )
        if len(cards) < 5 and len(encode([*cards, card]).encode()) <= 1500:
            cards.append(card)
    return cards
