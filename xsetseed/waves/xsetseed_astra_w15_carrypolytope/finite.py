"""Robust local rectangle and integer Walsh bounds for signed four-sparse carry."""

import sys
from pathlib import Path

import numpy as np

WAVES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WAVES / "xsetseed_astra_w10_frontier"))
from sparse_four import carry, walsh


def robust():
    sys.path.insert(0, str(WAVES / "xsetseed_astra_w14_stridecarry"))
    from rectangles import family, violation

    S, rectangles, raw = family(8)
    S = np.array(S)
    w = np.array(
        [
            2,
            6,
            4,
            3,
            5,
            5,
            1,
            9,
            2,
            6,
            24,
            9,
            7,
            0,
            3,
            0,
            3,
            0,
            11,
            8,
            9,
            6,
            2,
            28,
            0,
            8,
            23,
            27,
            3,
            10,
            6,
            4,
            8,
            0,
            4,
            8,
            2,
            0,
            12,
            7,
            3,
            7,
            0,
            4,
            26,
            12,
            0,
            6,
            11,
            6,
            0,
            17,
            5,
            0,
            3,
        ]
    )
    assert w.sum() == 375 and all(violation(m, w, 80) is None for m in rectangles)
    ok = np.zeros(256, bool)
    ok[S] = True

    # Represent the penalty as a multiple of 1/40.
    def check(numerator):
        max_defects = (2 * int(w.sum()) - 81) // (2 * numerator)
        target = 40 + numerator
        rounds = 0
        for delta in np.flatnonzero(~ok):
            compat = ok[delta ^ S[:, None] ^ S]
            keep = np.ones(w.size, bool)
            while True:
                good = compat[:, keep] @ w[keep]
                bad = (~compat[:, keep]) * w[keep]
                refund = np.sort(bad, axis=1)[:, -max_defects:].sum(axis=1)
                nxt = keep & (good + refund > target)
                rounds += 1
                if np.array_equal(keep, nxt):
                    break
                keep = nxt
            if w[keep].sum() > target:
                return False, rounds
        return True, rounds

    low, high = 100, 120
    assert not check(low)[0] and check(high)[0]
    while high - low > 1:
        mid = (low + high) // 2
        if check(mid)[0]:
            high = mid
        else:
            low = mid
    print(
        "width 9 closures, orbits, false differences, penalty numerator / 40, pruning passes",
        raw,
        len(rectangles),
        int((~ok).sum()),
        high,
        check(high)[1],
    )
    return high


def bound(r, caps, steps):
    ok, f = carry(r)
    n = len(f)
    regions = [np.flatnonzero(ok), np.flatnonzero(~ok)]
    # Each triple leak contributes 1 + indicator(two positive) + indicator(equal summands).
    blocks = [
        (0, 3, int(ok.sum())),
        (0, 2, 92),
        (0, 1, 16),
        (0, 3, 1),
        *((1, 1, c + 4) for c in caps),
        (1, 3, 4),
    ]
    blocks = [(regions[t], w, c) for t, w, c in blocks]
    scale = 65536

    def evaluate(z):
        witness = np.rint(scale * z).astype(np.int64)
        assert np.abs(witness).max() <= scale
        h = walsh(witness)
        total = int(h[ok].sum())
        for ids, w, count in blocks:
            v = np.maximum(0, -h[ids])
            total -= w * int(np.partition(v, len(v) - count)[-count:].sum())
        return total

    def project(x, weight, count):
        y = np.clip(x, 0, weight)
        if y.sum() <= weight * count:
            return y
        lo, hi = 0, float(x.max())
        for _ in range(12):
            v = (lo + hi) / 2
            if np.clip(x - v, 0, weight).sum() > weight * count:
                lo = v
            else:
                hi = v
        return np.clip(x - hi, 0, weight)

    z = np.clip(f / 10, -1, 1)
    xs = [np.zeros(len(ids)) for ids, _, _ in blocks]
    best = 0
    root = np.sqrt(n)
    for it in range(steps + 1):
        if it % 5 == 0:
            value = evaluate(z)
            best = max(best, value)
        h = walsh(z) / root
        bar = ok.astype(float)
        for i, (ids, w, c) in enumerate(blocks):
            x = project(xs[i] - 0.20 * h[ids], w, c)
            bar[ids] += 2 * x - xs[i]
            xs[i] = x
        z = np.clip(z + 0.60 * walsh(bar) / root, -1, 1)
    return best, n * scale


if __name__ == "__main__":
    assert robust() == 112
    for r, caps, steps, comparison in [
        (15, (135, 71, 71), 850, 10),
        (15, (135, 135, 135), 1000, 9.18),
        (14, (130, 130, 130), 500, 6.62),
    ]:
        value, unit = bound(r, caps, steps)
        print("width, caps, integer witness, unit", r, caps, value, unit, flush=True)
        assert 100 * value > round(100 * comparison) * unit
