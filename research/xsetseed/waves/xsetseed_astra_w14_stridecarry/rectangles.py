"""Local-load dual for unsigned carry rectangles, with integer min-cut checks."""

from collections import deque
from fractions import Fraction as F
from math import lcm

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow


def family(bits):
    n = 1 << bits
    allowed = [i for i in range(n) if not i & (i >> 1)]
    indices = {a: i for i, a in enumerate(allowed)}
    masks = [
        sum(1 << j for j, y in enumerate(allowed) if (x ^ y) in indices)
        for x in range(n)
    ]
    groups = {(1 << len(allowed)) - 1}
    for mask in masks:
        groups.update([g & mask for g in groups])
    rect = []
    signatures = set()
    for g in sorted(groups - {0}):
        x = [i for i, s in enumerate(masks) if s & g == g]
        y = [a for j, a in enumerate(allowed) if g >> j & 1]
        # Identify diagonal-XOR translates and transposes by a canonical signature.
        if len(x) > len(y):
            x, y = y, x
        sig = min(
            (tuple(sorted(a ^ v for a in xx)), tuple(sorted(a ^ v for a in yy)))
            for xx, yy in ((x, y), (y, x))
            if len(xx) == len(x)
            for v in xx
        )
        if sig in signatures:
            continue
        signatures.add(sig)
        rect.append(np.array([[indices[a ^ b] for b in y] for a in x]))
    return allowed, rect, len(groups) - 1


def coeff(ids, n):
    return 2 * np.bincount(ids.ravel(), minlength=n)


def violation(ids, w, scale):
    a, b = ids.shape
    q = 2 * w[ids]
    c = np.zeros((a + b + 2, a + b + 2), dtype=np.int64)
    c[-2, :a] = q.sum(axis=1)
    c[:a, a : a + b] = q
    c[: a + b, -1] = scale
    result = maximum_flow(csr_matrix(c), a + b, a + b + 1)
    if result.flow_value == q.sum():
        return None
    assert result.flow_value < q.sum()
    residual = c - result.flow.toarray()
    visit = {a + b}
    queue = deque([a + b])
    while queue:
        for v in np.flatnonzero(residual[queue.popleft()] > 0):
            if v not in visit:
                visit.add(v)
                queue.append(v)
    left = [i for i in range(a) if i in visit]
    right = [j for j in range(b) if a + j in visit]
    sub = ids[np.ix_(left, right)]
    assert int((2 * w[sub]).sum()) > scale * sum(sub.shape)
    return sub


def solve(bits):
    S, rect, raw = family(bits)
    rows = [(coeff(m, len(S)), sum(m.shape)) for m in rect]
    # Integer trial weights are rounded down so any separating cut is also a cut
    # against the real LP point (up to the solver's feasibility tolerance).
    scale = 1000000
    for step in range(40):
        a, b = zip(*rows)
        result = linprog(
            -np.ones(len(S)), A_ub=a, b_ub=b, bounds=(0, None), method="highs"
        )
        assert result.success
        w = np.maximum(0, np.floor(result.x * scale + 1e-5).astype(np.int64))
        bad = [s for m in rect if (s := violation(m, w, scale)) is not None]
        if not bad:
            break
        rows.extend((coeff(m, len(S)), sum(m.shape)) for m in bad)
    else:
        raise ArithmeticError("cut search failed")
    weights = [F(float(x)).limit_denominator(100000) for x in result.x]
    prices = [F(float(-x)).limit_denominator(100000) for x in result.ineqlin.marginals]
    den = lcm(*(q.denominator for q in weights))
    nums = np.array([int(q * den) for q in weights], dtype=np.int64)
    assert (
        min(weights) >= 0
        and min(prices) >= 0
        and all(violation(m, nums, den) is None for m in rect)
    )
    obj = sum(weights)
    assert sum(price * rhs for price, (_, rhs) in zip(prices, rows)) == obj
    for z in range(len(S)):
        assert sum(price * int(row[z]) for price, (row, _) in zip(prices, rows)) >= 1
    print(
        "width, anchored rectangles, orbits, LP constraints, exact local load",
        bits + 1,
        raw,
        len(rect),
        len(rows),
        obj,
        flush=True,
    )
    return obj


if __name__ == "__main__":
    assert solve(7) == F(15, 4)
    assert solve(8) == F(75, 16)
