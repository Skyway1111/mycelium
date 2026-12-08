"""Optimal adaptive and fixed-order bit tries on actual dense physical requests."""

import sys
from collections import defaultdict
from functools import cache
from itertools import permutations
from pathlib import Path

WAVES = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WAVES / "xsetseed_astra_w13_activeedge"))
from packing import line, physical_graph, solve


def counts(left, right, bits, bottom):
    masks = (1 << bits) - 1
    low = (1 << bottom) - 1
    projections = [
        {x & m for x in left} & {x & m for x in right} for m in range(masks + 1)
    ]

    def choices(mask, late):
        remaining = masks ^ mask
        if late and remaining & ~low:
            remaining &= ~low
        return [1 << i for i in range(bits) if remaining >> i & 1]

    @cache
    def fixed(mask, late):
        return len(projections[mask]) + min(
            (fixed(mask | b, late) for b in choices(mask, late)), default=0
        )

    @cache
    def adaptive(mask, value, late):
        if value not in projections[mask]:
            return 0
        return 1 + min(
            (
                adaptive(mask | b, value, late) + adaptive(mask | b, value | b, late)
                for b in choices(mask, late)
            ),
            default=0,
        )

    def cost(perm):
        mask = 0
        cost = len(projections[0])
        for i in perm:
            mask |= 1 << i
            cost += len(projections[mask])
        return cost

    order = tuple(range(bits))
    std, fix, adapt, latefix, lateadapt = (
        cost(order),
        fixed(0, False),
        adaptive(0, 0, False),
        fixed(0, True),
        adaptive(0, 0, True),
    )
    if bits <= 4:
        assert fix == min(cost(p) for p in permutations(order))
        assert latefix == min(
            cost(p)
            for p in permutations(order)
            if all(i >= bottom for i in p[: bits - bottom])
        )
    assert (
        adapt <= min(fix, lateadapt)
        and fix <= min(std, latefix)
        and lateadapt <= latefix
    )
    return std, fix, adapt, latefix, lateadapt


def audit(n, k, q, prime, i, j, stride):
    _, b, inv, *_ = line(n, prime, i, j)
    ell = n - k - 2 * b
    keep = [i for i in range(q) if not ell <= i < ell + k]

    def compact(v):
        return sum(((v >> x) & 1) << i for i, x in enumerate(keep))

    ab, bc, ca = physical_graph(n, k, q, inv, stride, 0x94D049BB133111EB % (1 << n))
    rights, cover = defaultdict(set), defaultdict(set)
    for c, a in ca:
        rights[a].add(compact(c))
    for b, c in bc:
        cover[b].add(compact(c))

    @cache
    def call(l, r):
        return counts(l, r, len(keep), ell)

    total = [0] * 5
    for a, b in ab:
        total = [
            s + v
            for s, v in zip(total, call(frozenset(cover[b]), frozenset(rights[a])))
        ]
    print("orders", n, stride, len(ab), ell, keep, total, flush=True)
    solve(n, k, q, inv, stride)


if __name__ == "__main__":
    for n, k, q, p, i, j in [
        (10, 1, 3, 5, 1, 1),
        (14, 1, 5, 7, 1, 2),
        (15, 2, 6, 13, 3, 1),
        (16, 2, 6, 13, 3, 1),
    ]:
        for g in (sum(1 << i for i in range(0, n, 2)), 0x9E3779B97F4A7C15 % (1 << n)):
            audit(n, k, q, p, i, j, g)
