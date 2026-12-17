"""Optional CUDA experiment: aligned indicators and accounting stay on the CPU."""

import operator
from time import perf_counter

from quantlab.domain.search import Factor, Group, Series


def predicate(node, values, xp):
    if isinstance(node, Group):
        children = [predicate(child, values, xp) for child in node.rules]
        if node.op == "not":
            return ~children[0]
        if node.op == "vote":
            return xp.sum(xp.stack(children), axis=0) >= node.minimum
        combine = xp.all if node.op == "all" else xp.any
        return combine(xp.stack(children), axis=0)
    left = values(node.left)
    right = values(node.right) if isinstance(node.right, (Series, Factor)) else node.right
    if node.op.startswith("cross_"):
        signs = xp.sign(left - right)
        nonzero = xp.flatnonzero(signs)
        delta = xp.diff(signs[nonzero])
        out = xp.zeros_like(signs, dtype=bool)
        out[nonzero[1:]] = delta == (2 if node.op == "cross_up" else -2)
        return out
    return getattr(operator, node.op)(left, right)


class CudaRules:
    def __init__(self):
        start = perf_counter()
        import cupy as cp

        self.cp = cp
        self.stream = cp.cuda.Stream.null
        cp.zeros(1)
        self.stream.synchronize()
        self.stats = dict(
            device=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
            cupy=cp.__version__,
            init_ms=(perf_counter() - start) * 1000,
            transfer_ms=0.0,
            transfer_bytes=0,
        )

    def events(self, signals, strategy):
        cp = self.cp
        arrays = {}

        def values(spec):
            if spec not in arrays:
                host = signals.values(spec)
                self.stream.synchronize()
                start = perf_counter()
                arrays[spec] = cp.asarray(host)
                self.stream.synchronize()
                self.stats["transfer_ms"] += (perf_counter() - start) * 1000
                self.stats["transfer_bytes"] += host.nbytes
            return arrays[spec]

        if strategy.direction:
            from .directional import masks

            result = masks(
                strategy.direction,
                {k: predicate(v, values, cp)[1:] for k, v in strategy.active()},
                cp,
            )
        else:
            entry = predicate(strategy.entry, values, cp)
            exit_mask = predicate(strategy.exit, values, cp)
            result = cp.where(exit_mask, -1, entry).astype(cp.int8)[1:]
        self.stream.synchronize()
        start = perf_counter()
        host = cp.asnumpy(result)
        self.stats["transfer_ms"] += (perf_counter() - start) * 1000
        self.stats["transfer_bytes"] += host.nbytes
        return host
