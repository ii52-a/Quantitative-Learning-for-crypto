"""Offline, bounded gap enumeration. No evaluations, downloads or finalization."""

import json
from collections import Counter, defaultdict
from contextlib import nullcontext
from itertools import batched
from time import monotonic

from quantlab.data.bars import bounds, now_ms
from quantlab.data.catalog import Snapshot
from quantlab.data.service import shift, window
from quantlab.domain.mapping import (
    describe,
    evaluation_context,
    family_id,
    identify,
    signature_size,
)
from quantlab.domain.scope import Scope
from quantlab.domain.search import SearchPlan, digest
from quantlab.infrastructure.exposure import protected_ranges
from quantlab.infrastructure.maintenance import reader
from quantlab.infrastructure.mapping import MappingStore
from quantlab.infrastructure.search_store import SearchStore

from .backtest import WARMUP, aligned_history
from .library import resolve_plan
from .search import load

MAX_TARGETS = 1_000_000


def prepare(root, request: Scope):
    """Resolve moving references before enqueue. Persist the exact input for replay."""
    plan = request.plan
    pinned = None
    if request.study:
        meta, _, _ = load(SearchStore(root, request.study), limit=0)
        plan = SearchPlan.model_validate(meta["plan"])
        pinned = meta["market"]
        plan = plan.model_copy(
            update={
                "market": plan.market.model_copy(
                    update=dict(version=pinned["version"], start=pinned["start"])
                )
            }
        )
    if request.ranges:
        space = dict(plan.space)
        for name, axis in request.ranges.items():
            space[name] = axis.values()
        plan = SearchPlan.model_validate({**plan.model_dump(), "space": space})
    if request.axes and not set(request.axes) <= plan.space.keys():
        raise ValueError("Unknown preview axes")
    plan = resolve_plan(root, plan)
    selector = plan.market
    if pinned is None:
        snap = Snapshot(root, selector.dataset, selector.version)
        pinned = dict(
            version=snap.version,
            **{k: snap.meta[k] for k in ("dataset", "source", "symbol", "synthetic")},
        )
        if selector.symbol and selector.symbol != pinned["symbol"]:
            raise ValueError("Dataset symbol mismatch")
        if selector.start is None and request.start is None:
            last = snap.describe()["intervals"].get(selector.interval, {}).get("last")
            if last is None:
                raise ValueError("Specify a UTC start when decision candles are missing")
            selector = selector.model_copy(
                update=dict(
                    start=shift(
                        last, selector.interval, 1 - plan.split.development - plan.split.test
                    )
                )
            )
    start = request.start if request.start is not None else selector.start
    if bounds(start, start, selector.interval)[0] != start:
        raise ValueError("Start must be aligned to the decision interval")
    selector = selector.model_copy(
        update=dict(version=pinned["version"], symbol=pinned["symbol"], start=start)
    )
    plan = plan.model_copy(update=dict(market=selector))
    market = dict(
        interval=selector.interval,
        **{k: pinned[k] for k in ("dataset", "version", "source", "symbol", "synthetic")},
    )
    return dict(
        study_id=plan.study_id,
        plan=plan.model_dump(mode="json"),
        market=market,
        options=request.model_dump(mode="json", exclude={"plan", "ranges"}),
    )


def windows(plan, market, options):
    tf = market["interval"]
    start = plan.market.start
    while True:
        test = shift(start, tf, plan.split.development)
        yield dict(
            **market, start=start, test_start=test, end_exclusive=shift(test, tf, plan.split.test)
        )
        if options["stop"] is None:
            return
        start = shift(start, tf, options["step_bars"])
        if start >= options["stop"]:
            return


def check_input(root, market, plan, periods):
    """Match the runner's warmup and contiguous-data checks without computing signals."""
    errors = {}
    try:
        snap = Snapshot(root, market["dataset"], market["version"])
        bars = plan.split.development + plan.split.test
        frame = window(snap, market["interval"], bars, WARMUP, market["start"])
    except (LookupError, FileNotFoundError):
        return "missing_market", errors
    except ValueError as exc:
        return (
            "damaged_data" if "Checksum" in str(exc) or "Corrupt" in str(exc) else "missing_candles"
        ), errors
    if plan.isolated:
        from .directional import Minutes

        if plan.costs.risk and plan.costs.risk.funding:
            try:
                plan.costs.risk.funding.check(
                    market["start"], market["end_exclusive"], snap.meta["symbol"]
                )
            except ValueError:
                return "missing_funding", errors
        try:
            Minutes(snap, frame.tail(bars))
        except (FileNotFoundError, LookupError, ValueError) as exc:
            return ("damaged_data" if "Checksum" in str(exc) else "missing_minutes"), errors
    for tf in periods:
        try:
            aligned_history(
                snap, tf, market["start"], frame["available_at"].to_numpy()[WARMUP - 1 :]
            )
        except (FileNotFoundError, LookupError, ValueError) as exc:
            errors[tf] = "damaged_data" if "Checksum" in str(exc) else "missing_confirmation"
    return None, errors


def protections(root, markets):
    symbol = markets[0]["symbol"]
    ranges = list(protected_ranges(root, symbol))
    ranges.extend((m["test_start"], m["end_exclusive"]) for m in markets)
    merged = []
    for start, stop in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return merged


def totals(counts):
    h, g, b = (counts[k] for k in ("mapped", "gap", "blocked"))
    d = h + g + b
    return dict(
        target=d,
        mapped=h,
        gaps=g,
        blocked=b,
        protected=counts["protected"],
        coverage=h / d if d else None,
        unreplayable=counts["unreplayable"],
        unverified=counts["unverified"],
    )


def legacy(root, study):
    if not study:
        return set()
    store = SearchStore(root, study)
    meta, _, _ = load(store, limit=0)
    old = SearchPlan.model_validate(meta["plan"])
    with reader(store.path) as db:
        rows = db.execute("SELECT json_extract(payload,'$.evaluation_id'), payload FROM results")
        return {
            eid
            or describe(
                old, meta["market"], old.expand(json.loads(row)["indices"])[1], WARMUP
            ).evaluation_id
            for eid, row in rows
        }


def warmup_start(market, period):
    start = market["start"]
    return shift(bounds(start, start, period)[0], period, -WARMUP)


def normalize(spec, tick=lambda *args: None):
    """Build only the strategy and window dimensions, never their Cartesian product."""
    plan = SearchPlan.model_validate(spec["plan"])
    options = spec["options"]
    axes = options["axes"]
    candidates, higher = plan.candidates()
    markets = []
    for market in windows(plan, spec["market"], options):
        markets.append(market)
        if len(markets) > 1000 or len(markets) * len(candidates) > MAX_TARGETS:
            raise ValueError("Split the preview into <=1000 windows and <=1000000 candidates")
    context = evaluation_context(plan, markets[0], WARMUP)
    strategies = {}
    for i, (_key, indices) in enumerate(candidates.items(), 1):
        params, strategy = plan.expand(indices)
        rules, indicators = identify(strategy, plan.market.interval)
        family = family_id(rules, indicators)
        if options.get("family_id") and family != options["family_id"]:
            tick("normalize", i, len(candidates), len(strategies))
            continue
        strategies.setdefault(
            digest(rules),
            dict(
                family_id=family,
                higher=sorted(strategy.periods(plan.market.interval) - {plan.market.interval}),
                indices=indices,
                axis=[indices[k] if k in params else -1 for k in axes] if axes else [],
            ),
        )
        tick("normalize", i, len(candidates), len(strategies))
    if not strategies:
        raise ValueError("所选范围内没有匹配的策略，请检查计划和家族 ID")
    scope_id = digest(["preview.v1", context, markets, sorted(strategies)])
    return scope_id, markets, strategies, higher, context


def preview_id(scope_id, spec, guards, stamp, engine):
    return digest([scope_id, spec, guards, engine, stamp])


def preview(root, spec, *, progress=None, stop=None, write=None, normalized=None):
    plan = SearchPlan.model_validate(spec["plan"])
    options = spec["options"]
    axes = options["axes"]
    last_update = monotonic()

    def tick(stage, current, total, unique):
        nonlocal last_update
        if stop and stop():
            raise InterruptedError("预览已取消")
        if progress and (monotonic() - last_update >= 0.25 or current == total):
            progress(dict(phase=stage, current=current, total=total, unique=unique))
            last_update = monotonic()

    scope_id, markets, strategies, higher, context = normalized or normalize(spec, tick)
    unique = len(strategies) * len(markets)
    guards = protections(root, markets)
    pending = legacy(root, options["study"])
    store = MappingStore(root)
    families = defaultdict(Counter)
    cells = defaultdict(Counter)
    counts = Counter()
    reasons = Counter()
    examples = []
    done = 0
    stamp = now_ms()
    with store.read() if store.path.is_file() else nullcontext() as db:
        for m in markets:
            problem, errors = check_input(root, m, plan, higher)
            ctx = {**context, "market": m}
            warm = {tf: warmup_start(m, tf) for tf in [*higher, m["interval"]]}
            protected = {
                tf
                for tf, begin in warm.items()
                if any(begin < end and start < m["test_start"] for start, end in guards)
            }
            for batch in batched(strategies.items(), 500):
                keys = {digest([ctx, sid]): (sid, item) for sid, item in batch}
                known = set()
                if db:
                    marks = ",".join("?" for _ in keys)
                    known = {
                        row[0].hex()
                        for row in db.execute(
                            f"SELECT e.hash FROM evaluations e JOIN reports r ON r.id=e.report_id WHERE e.hash IN ({marks})",
                            tuple(map(bytes.fromhex, keys)),
                        )
                    }
                for eid, (sid, item) in keys.items():
                    family = item["family_id"]
                    reason = problem or next(
                        (errors[tf] for tf in item["higher"] if tf in errors), None
                    )
                    if protected.intersection([m["interval"], *item["higher"]]):
                        state = "protected"
                        reason = "holdout_overlap"
                    elif eid in known:
                        state = "mapped"
                    else:
                        state = "blocked" if reason else "gap"
                    if reason:
                        reasons[reason] += 1
                    unverified = eid in pending and state in ("gap", "blocked")
                    cell = tuple(item["axis"]) if axes else (m["start"], family)
                    counters = [counts, families[family]]
                    if cell in cells or len(cells) < 2500:
                        counters.append(cells[cell])
                    for counter in counters:
                        counter[state] += 1
                        counter["unreplayable"] += int(bool(reason) and state == "mapped")
                        counter["unverified"] += int(unverified)
                    row = dict(
                        evaluation_id=eid,
                        strategy_id=sid,
                        family_id=family,
                        start_ms=m["start"],
                        indices=item["indices"],
                        state=state,
                        reason=reason,
                        unverified=unverified,
                        x=cell[0],
                        y=cell[1],
                    )
                    if write:
                        write(row)
                    if state == "gap" and len(examples) < 20:
                        examples.append(row)
                done += len(batch)
                tick("lookup", done, unique, done)
    quotas = options["family_limits"]
    available = sum(min(c["gap"], quotas.get(f, c["gap"])) for f, c in families.items())
    budget = options["max_new"]
    allowed = available if budget is None else min(available, budget)
    bytes_per_signature = signature_size(context["engine"], plan.split.development)
    if options["max_bytes"] is not None:
        allowed = min(allowed, options["max_bytes"] // bytes_per_signature)
    raw = sum(1 for _ in plan.assignments()) * len(markets)
    return dict(
        scope_id=scope_id,
        engine=context["engine"],
        as_of_ms=stamp,
        protection_id=digest(guards),
        protection_count=len(guards),
        preview_id=preview_id(scope_id, spec, guards, stamp, context["engine"]),
        market=spec["market"],
        windows=len(markets),
        raw=raw,
        unique=unique,
        **totals(counts),
        reasons=dict(reasons),
        examples=examples,
        families=[dict(family_id=f, **totals(c)) for f, c in list(families.items())[:200]],
        axes=axes,
        cell_count=len({tuple(v["axis"]) for v in strategies.values()})
        if axes
        else len(markets) * len(families),
        cells=[dict(x=x, y=y, **totals(c)) for (x, y), c in list(cells.items())[:2500]],
        budget_cap=allowed,
        remaining=counts["gap"] - allowed,
        signature_bytes=allowed * bytes_per_signature,
        limits=options,
    )
