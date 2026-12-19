"""Rank numeric workbench combinations without building the Cartesian product."""

from array import array
from bisect import bisect_left, bisect_right
from math import prod
from random import Random


def blocks(space, relations):
    # Each group is a union of disjoint rectangles. MACD constraints share slow.
    groups = []
    remaining = set(space)
    pending = sorted(relations, key=lambda r: r.left == "slow")
    rejected = {}
    total = prod(map(len, space.values()))
    while pending:
        first = pending.pop(0)
        pivot = first.right
        related = [first] + [r for r in pending if r.left == pivot]
        pending = [r for r in pending if r not in related]
        group = [{pivot: [i]} for i in range(len(space[pivot]))]
        remaining.remove(pivot)
        for r in related:
            axis = r.left if r.right == pivot else r.right
            remaining.remove(axis)
            before = sum(volume(row) for row in group) * len(space[axis])
            values = space[axis]
            order = memoryview(array("I", sorted(range(len(values)), key=values.__getitem__)))
            sorted_values = [values[i] for i in order]
            for row in group:
                value = space[pivot][row[pivot][0]]
                if r.sum_limit is not None:
                    row[axis] = order[: bisect_right(sorted_values, r.sum_limit - value)]
                elif r.right == pivot:
                    row[axis] = order[: bisect_left(sorted_values, value)]
                else:
                    row[axis] = order[bisect_right(sorted_values, value) :]
            after = sum(volume(row) for row in group)
            if after < before:
                reason = (
                    "慢线与信号线之和不能超过 301"
                    if r.sum_limit
                    else ("快线须小于慢线" if r.left == "fast" else "低位须小于高位")
                )
                rejected[reason] = rejected.get(reason, 0) + total * (before - after) // before
                total = total * after // before
            if not total:
                raise ValueError("、".join(rejected))
        groups.append(group)
    dormant = 0
    if "atr_period" in space and all(0 in space.get(k, [0]) for k in ("stop", "take")):
        # Partition by first enabled distance. Both disabled use one ATR period.
        group = []
        prefix = {}
        for k in ("stop", "take"):
            if k not in space:
                continue
            other = {"take": range(len(space["take"]))} if k == "stop" and "take" in space else {}
            group.append(
                {
                    **prefix,
                    k: [i for i, v in enumerate(space[k]) if v],
                    **other,
                    "atr_period": range(len(space["atr_period"])),
                }
            )
            prefix[k] = [space[k].index(0)]
        group.append({**prefix, "atr_period": [0]})
        size = prod(len(space[k]) for k in group[-1])
        dormant = total // size * (len(space["atr_period"]) - 1)
        remaining.difference_update(group[-1])
        groups.append(group)
    groups.append([{k: range(len(space[k])) for k in sorted(remaining)}])
    return groups, total - dormant, rejected, dormant


def volume(row):
    return prod(map(len, row.values()))


def draw(groups, size, budget, seed):
    """Partial Fisher-Yates. Extending the budget preserves the sampled prefix."""
    rng = Random(seed)
    swaps = {}
    tables = [[(volume(row), row) for row in group] for group in groups]
    from itertools import accumulate

    ends = [list(accumulate(n for n, _ in table)) for table in tables]
    for i in range(min(size, budget)):
        j = rng.randrange(i, size) if seed is not None else i
        rank = swaps.get(j, j)
        swaps[j] = swaps.get(i, i)
        indices = {}
        for table, limits in zip(tables, ends, strict=True):
            rank, offset = divmod(rank, limits[-1])
            pos = bisect_right(limits, offset)
            if pos:
                offset -= limits[pos - 1]
            for key, options in table[pos][1].items():
                offset, index = divmod(offset, len(options))
                indices[key] = options[index]
        yield indices
