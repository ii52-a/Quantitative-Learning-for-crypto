"""Deterministic isolated linear perpetual. Prices are trade-bar proxies, not marks."""

from copy import deepcopy
from decimal import Decimal

from quantlab.domain.simulation import Order, Simulation

EPS = 1e-10


def opening(config: Simulation, price):
    return dict(
        clock=config.start,
        round=0,
        status="active",
        owner=config.owner,
        steps=0,
        cash=config.initial,
        peak=config.initial,
        price=price,
        qty=0.0,
        entry=0.0,
        leverage=1,
        stop=None,
        take=None,
        orders=[],
        serial=0,
        window=config.window,
        interval=1,
        metrics=dict(
            maker=0.0,
            taker=0.0,
            funding=0.0,
            penalties=0.0,
            slippage=0.0,
            long=0.0,
            short=0.0,
            bars=0,
            held=0,
            max_drawdown_pct=0.0,
            max_effective_leverage=0.0,
            fills=0,
            rejections=0,
            ambiguous=0,
            forced_exit=False,
        ),
        events=[],
        wake="start",
    )


def account(c, s):
    q = s["qty"]
    equity = s["cash"] + q * (s["price"] - s["entry"])
    n = abs(q) * s["entry"]
    margin = n / s["leverage"]
    reserved = sum(o.get("reserve", 0) for o in s["orders"])
    floor = max(c.initial * (1 - c.max_loss), s["peak"] * (1 - c.max_drawdown))
    return dict(
        equity=equity,
        margin=margin,
        reserved=reserved,
        available=max(0, min(s["cash"], equity) * c.max_margin - margin - reserved),
        risk_remaining=max(0, equity - floor),
        notional_remaining=max(
            0, c.max_notional - abs(q) * s["price"] - sum(o.get("notional", 0) for o in s["orders"])
        ),
    )


def mark(c, s, price):
    s["price"] = price
    equity = s["cash"] + s["qty"] * (price - s["entry"])
    s["peak"] = max(s["peak"], equity)
    m = s["metrics"]
    m["max_drawdown_pct"] = max(m["max_drawdown_pct"], 100 * (1 - equity / s["peak"]))
    if equity > 0:
        m["max_effective_leverage"] = max(
            m["max_effective_leverage"], abs(s["qty"] * price) / equity
        )


def liquidation(c, s):
    q = s["qty"]
    sign = 1 if q > 0 else -1
    return s["entry"] * (1 - sign / s["leverage"]) / (1 - sign * c.maintenance)


def bracket(q, price, stop, take):
    if (stop and q * (price - stop) <= 0) or (take and q * (take - price) <= 0):
        raise ValueError("Protection prices must be on opposite sides of the current price")


def reserve(c, s):
    for o in s["orders"]:
        if o["op"] == "alert" or o["reduce_only"]:
            continue
        o["reserve"] = o["notional"] * (1 / s["leverage"] + max(c.maker, c.taker))
    a = account(c, s)
    if a["margin"] + a["reserved"] > min(s["cash"], a["equity"]) * c.max_margin + EPS:
        raise ValueError("Insufficient available margin including fees")
    if (
        sum(o.get("notional", 0) for o in s["orders"]) + abs(s["qty"]) * s["price"]
        > c.max_notional + EPS
    ):
        raise ValueError("Maximum notional exceeded")
    if s["qty"] and s["qty"] * (s["price"] - liquidation(c, s)) <= 0:
        raise ValueError("Below maintenance margin")


def submit(c, s, action):
    op = action.op
    if c.filters and op in ("protect", "order", "reverse"):
        for key in ("limit", "stop", "take"):
            c.filters.validate_price(getattr(action, key, None))
        if op != "protect" and c.filters.quantity(action.qty) != action.qty:
            raise ValueError("Quantity off step grid")
        if (
            op == "order"
            and not action.reduce_only
            and action.qty * (action.limit or s["price"]) < c.filters.min_notional
        ):
            raise ValueError("Below minimum notional")
    if op == "reverse":
        if not s["qty"] or any(o["op"] == "order" for o in s["orders"]):
            raise ValueError("Reverse requires a position and no other trading orders")
        submit(
            c,
            s,
            Order(
                op="order",
                side="sell" if s["qty"] > 0 else "buy",
                qty=abs(s["qty"]),
                reduce_only=True,
            ),
        )
        s["orders"][-1]["reverse_qty"] = action.qty
        return
    if op in ("order", "replace") and any("reverse_qty" in o for o in s["orders"]):
        raise ValueError("Cancel the pending reversal first")
    if op in ("cancel", "replace"):
        target = next((o for o in s["orders"] if o["id"] == action.id), None)
        if not target:
            raise ValueError("Unknown pending order")
        s["orders"].remove(target)
        if op == "cancel":
            return
        return submit(c, s, action.order)
    if op == "leverage":
        if action.value > c.max_leverage or action.value * c.maintenance >= 1:
            raise ValueError("Leverage exceeds risk limit")
        s["leverage"] = action.value
        reserve(c, s)
    elif op == "protect":
        if not s["qty"]:
            raise ValueError("No position to protect")
        bracket(s["qty"], s["price"], action.stop, action.take)
        s.update(stop=action.stop, take=action.take)
    else:
        if len(s["orders"]) >= 64:
            raise ValueError("Pending order limit")
        o = action.model_dump()
        s["serial"] += 1
        o.update(id=s["serial"], new=True)
        if op == "order":
            sign = 1 if action.side == "buy" else -1
            o["sign"] = sign
            if action.reduce_only:
                if s["qty"] * sign >= 0:
                    raise ValueError("Reduction would open exposure")
            else:
                if sign * s["qty"] < 0 or any(
                    x.get("notional") and x["sign"] != sign for x in s["orders"]
                ):
                    raise ValueError("Flatten or cancel opposing entries first")
                price = action.limit or s["price"]
                bracket(sign, price, action.stop, action.take)
                o["notional"] = price * action.qty
        if o.get("notional"):
            # A rejected second leg must never become a resting order.
            reserve(c, {**s, "orders": [*s["orders"], o]})
        s["orders"].append(o)


class Bar:
    def __init__(self, c, s, row):
        self.c, self.s = c, s
        self.time = row["open_time"]
        self.volume = (
            float(Decimal(str(row["volume"])) * Decimal(str(c.participation)))
            if c.filters
            else row["volume"] * c.participation
        )
        self.held = bool(s["qty"])
        self.tried = set()

    def emit(self, event, **values):
        self.s["events"].append(dict(event=event, minute=self.time, **values))

    def exit(self, reason, price, qty=None, maker=False, limit=None, order_id=None):
        c, s = self.c, self.s
        sign = 1 if s["qty"] > 0 else -1
        size = min(abs(s["qty"]), qty or abs(s["qty"]))
        fill = price if maker else price * (1 - sign * c.slippage_bps / 10000)
        if c.filters:
            fill = c.filters.price(price, -sign, 0 if maker else c.slippage_bps)
        if limit:
            fill = max(limit, fill) if sign > 0 else min(limit, fill)
        pnl = sign * size * (fill - s["entry"])
        penalty = fill * size * c.liquidation_fee if reason == "liquidation" else 0.0
        fee = size * fill * (c.maker if maker else c.taker)
        adjustment = 0.0
        if reason == "liquidation":
            adjustment = max(0, -size * s["entry"] / s["leverage"] - pnl + penalty + fee)
        s["cash"] += pnl - fee - penalty + adjustment
        s["metrics"]["long" if sign > 0 else "short"] += pnl + adjustment
        s["metrics"]["penalties"] += penalty
        self.record(
            reason,
            -sign * size,
            price,
            fill,
            fee,
            maker,
            order_id,
            pnl=pnl,
            penalty=penalty,
            isolated_credit=adjustment,
        )
        if c.filters:
            s["qty"] = float(Decimal(str(s["qty"])) - sign * Decimal(str(size)))
        else:
            s["qty"] -= sign * size
        if abs(s["qty"]) < EPS:
            for o in s["orders"]:
                if o["op"] == "order":
                    self.emit("cancelled", id=o["id"], reason="flat")
            s.update(
                qty=0.0,
                entry=0.0,
                stop=None,
                take=None,
                orders=[o for o in s["orders"] if o["op"] == "alert"],
            )
        if reason == "liquidation":
            s["status"] = "liquidated"
        if reason in ("end", "cancel", "risk"):
            s["metrics"]["forced_exit"] = True

    def record(self, reason, qty, reference, price, fee, maker, oid, **extra):
        role = "maker" if maker else "taker"
        m = self.s["metrics"]
        m["fills"] += 1
        m[role] += fee
        slip = (price - reference) * qty
        m["slippage"] += slip
        self.emit(
            "fill",
            reason=reason,
            id=oid,
            qty=qty,
            price=price,
            fee=fee,
            role=role,
            slippage=slip,
            **extra,
        )

    def match(self, o, price):
        c, s = self.c, self.s
        s["orders"].remove(o)
        self.tried.add(o["id"])
        if o["op"] == "alert":
            self.emit("alert", id=o["id"], price=price)
            return

        def reject(reason):
            s["metrics"]["rejections"] += 1
            self.emit("rejected", reason=reason, id=o["id"])

        sign, limit = o["sign"], o["limit"]
        maker = bool(limit and not o["new"])
        if o["post_only"] and not maker:
            reject("post-only would cross")
            return
        size = min(o["qty"], self.volume)
        if o["reduce_only"]:
            size = min(size, abs(s["qty"]))
        if c.filters:
            size = c.filters.quantity(size)
        if size > EPS:
            if o["reduce_only"]:
                self.exit("reduce", price, size, maker, limit, o["id"])
            else:
                fill = price if maker else price * (1 + sign * c.slippage_bps / 10000)
                if c.filters:
                    fill = c.filters.price(price, sign, 0 if maker else c.slippage_bps)
                if limit:
                    fill = min(limit, fill) if sign > 0 else max(limit, fill)
                if c.filters and fill * o["qty"] < c.filters.min_notional and o["new"]:
                    reject("Below minimum notional")
                    return
                fee = size * fill * (c.maker if maker else c.taker)
                n = abs(s["qty"]) * s["entry"] + size * fill
                qty = s["qty"] + sign * size
                if c.filters:
                    qty = float(Decimal(str(s["qty"])) + sign * Decimal(str(size)))
                candidate = {
                    **s,
                    "qty": qty,
                    "entry": n / abs(qty),
                    "cash": s["cash"] - fee,
                    "price": price,
                }
                try:
                    reserve(c, candidate)
                except ValueError as exc:
                    reject(str(exc))
                    return
                s.update(candidate)
                if o["stop"] or o["take"]:
                    s.update(stop=o["stop"], take=o["take"])
                if "distances" in s:
                    # Apply to the actual fill, including partial and reverse entries,
                    # before walking either possible intraminute path.
                    for name, offset in zip(("stop", "take"), s["distances"], strict=True):
                        if offset:
                            distance = offset * fill / 100 if s["relative"] else offset
                            target = fill + sign * distance * (1 if name == "take" else -1)
                            if target > 0 and (not c.filters or target >= c.filters.tick):
                                s[name] = c.filters.price(target, -sign) if c.filters else target
                self.held = True
                self.record("entry", sign * size, price, fill, fee, maker, o["id"])
            self.volume = (
                float(Decimal(str(self.volume)) - Decimal(str(size)))
                if c.filters
                else self.volume - size
            )
        if "reverse_qty" in o and not s["qty"]:
            self.check(price)
            if s["status"] == "active":
                try:
                    submit(c, s, Order(op="order", side=o["side"], qty=o["reverse_qty"]))
                except ValueError as exc:
                    reject(str(exc))
                else:
                    self.match(s["orders"][-1], price)
            return
        remaining = (
            float(Decimal(str(o["qty"])) - Decimal(str(size))) if c.filters else o["qty"] - size
        )
        if remaining > EPS and (not o["reduce_only"] or s["qty"]):
            if not limit:
                reject("Unfilled market remainder")
                return
            o.update(qty=remaining, new=False)
            if not o["reduce_only"]:
                o["notional"] = limit * remaining
                try:
                    reserve(c, {**s, "orders": [*s["orders"], o]})
                except ValueError as exc:
                    reject(str(exc))
                    return
            s["orders"].append(o)

    def check(self, p):
        c, s = self.c, self.s
        q = s["qty"]
        if q:
            if q * (p - liquidation(c, s)) <= 0:
                self.exit("liquidation", p)
            elif s["stop"] and q * (p - s["stop"]) <= 0:
                self.exit("stop", p)
            elif s["take"] and q * (p - s["take"]) >= 0:
                self.exit("take", p, maker=True)
        mark(c, s, p)
        if s["status"] == "active" and (
            account(c, s)["risk_remaining"] <= EPS or abs(s["qty"]) * p > c.max_notional + EPS
        ):
            if s["qty"]:
                self.exit("risk", p)
            s["status"] = "risk_stop"
            self.emit("risk_stop", price=p)
            mark(c, s, p)

    def point(self, p, previous):
        s = self.s
        self.check(p)
        for o in list(s["orders"]):
            if s["status"] != "active":
                break
            if o not in s["orders"] or o["id"] in self.tried:
                continue
            if o["op"] == "alert":
                hit = (p - o["price"]) * (previous - o["price"]) <= 0
            else:
                hit = not o["limit"] or o["sign"] * (p - o["limit"]) <= 0
            if hit:
                self.match(o, p)
                self.check(p)
            o["new"] = False

    def path(self, points):
        # At a gap only the open is executable. Traverse each later segment in price order.
        c, s = self.c, self.s
        p = points[0]
        point = c.funding.point(self.time) if c.funding else None
        if s["qty"] and point:
            cost = s["qty"] * point.mark * point.rate
            s["cash"] -= cost
            s["metrics"]["funding"] += cost
            self.emit(
                "funding", cost=cost, rate=point.rate, mark=point.mark, source=c.funding.source
            )
        elif s["qty"] and self.time % 28800000 == 0 and c.funding_rate:
            cost = s["qty"] * p * c.funding_rate
            s["cash"] -= cost
            s["metrics"]["funding"] += cost
            self.emit("funding", cost=cost)
        self.point(p, s["price"])
        for end in points[1:]:
            while end != p and s["status"] == "active":
                levels = [end]
                if s["qty"]:
                    floor = max(c.initial * (1 - c.max_loss), s["peak"] * (1 - c.max_drawdown))
                    risk_price = s["entry"] + (floor - s["cash"]) / s["qty"]
                    # Stop on the first adverse crossing instead of filling at the terminal extreme.
                    levels.extend(
                        [
                            s["stop"],
                            s["take"],
                            liquidation(c, s),
                            risk_price,
                            (c.max_notional + 2 * EPS) / abs(s["qty"]),
                        ]
                    )
                levels.extend(o.get("price") or o.get("limit") for o in s["orders"])
                target = (
                    min((v for v in levels if v and p < v <= end), default=end)
                    if end > p
                    else max((v for v in levels if v and end <= v < p), default=end)
                )
                self.point(target, p)
                p = target
        return self


def advance(c, s, row):
    o, h, low, close = (row[k] for k in ("open", "high", "low", "close"))
    if s["qty"] or s["orders"]:
        first = Bar(c, deepcopy(s), row).path((o, low, h, close))
        second = Bar(c, s, row).path((o, h, low, close))

        def value(bar):
            return account(c, bar.s)["equity"], -bar.s["metrics"]["max_drawdown_pct"]

        chosen = min(first, second, key=value)
        ambiguous = (
            first.s["events"] != second.s["events"] or first.s["status"] != second.s["status"]
        )
        s = chosen.s
        s["metrics"]["held"] += int(chosen.held)
        if ambiguous:
            s["metrics"]["ambiguous"] += 1
            chosen.emit("ambiguous", path="low_first" if chosen is first else "high_first")
    else:
        mark(c, s, close)
    s["metrics"]["bars"] += 1
    s["clock"] = row["available_at"]
    if s["status"] != "active" or s["clock"] == c.end:
        finish(c, s, "completed" if s["status"] == "active" else s["status"])
    return s


def finish(c, s, status):
    if s["qty"]:
        Bar(c, s, {"open_time": s["clock"] - 60000, "volume": 0}).exit(
            "end" if status == "completed" else "cancel", s["price"]
        )
    s.update(status=status, orders=[], wake=status)
    mark(c, s, s["price"])
