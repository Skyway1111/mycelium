"""Exact small-width cell populations on the Wave 5 affine chart construction."""

from collections import Counter, defaultdict
import json
from math import log, log2
from pathlib import Path
from random import Random
import sys

from quotient import combine, put, unax, values

WAVES = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WAVES / "xsetseed_astra_w3_lll"))
from lattice import lll


def reduce(pivots, x):
    for i in sorted(pivots, reverse=True):
        if (x >> i) & 1:
            x ^= pivots[i]
    return x


def basis(rng, bits):
    pivots, out = {}, []
    while len(out) < bits:
        v = rng.getrandbits(bits)
        if put(pivots, v):
            out.append(v)
    return out


def census(n, k, q, inv):
    rng = Random(7654 + n)
    a, b = (30 * n + 32) // 64, (27 * n + 32) // 64
    bits = n - k
    m = 1 << bits
    d0 = n - 2 * k
    stride = 0x9E3779B97F4A7C15 % (1 << n)
    cuts = (n - k - b, n - k - 2 * b)
    weights = [2 * ((1 << (n - a)) - 1), (1 << k) - 1, (1 << k) - 1]
    cs = [inv * (1 << i) % m for i in cuts]
    template = [[1, *cs], [0, m, 0], [0, 0, m]]
    reduced = lll([[z * w for z, w in zip(row, weights)] for row in template])
    shifts = [min(bits, (sum(map(abs, row)) - 1).bit_length()) for row in reduced]
    bins = [m >> i for i in shifts]
    directions = [abs(row[0] // weights[0]) for row in reduced]
    clear = (m - 1) ^ sum(((1 << k) - 1) << u for u in cuts)

    def cell(x):
        return tuple((x * v % m) >> i for v, i in zip(directions, shifts))

    qmask = (1 << q) - 1
    omit = {}
    for i in range(bits, n):
        put(omit, unax(1 << i, b, n) & qmask)

    def key(x):
        return reduce(omit, unax(x, b, n) & qmask)

    left, right = basis(rng, bits), basis(rng, bits)
    image = {}
    for x in right[:k]:
        put(image, key(x))
    lc = values(0, left[:k])
    rc = values(0, right[:k])
    target = rng.getrandbits(d0)
    hist = Counter()
    classes = defaultdict(lambda: [0, set()])
    for block in range(1 << d0):
        left0 = combine(left[k:], block)
        right0 = combine(right[k:], block ^ target)
        coset = reduce(image, key(right0))
        cells = {cell(inv * (unax(left0 ^ l, b, n) & clear)) for l in lc}
        short = [
            (cell(inv * (unax(right0 ^ h, b, n) & clear) - stride), key(right0 ^ h)) for h in rc
        ]
        for c in cells:
            neighbors = {
                v
                for z, v in short
                if all(min((x - y) % g, (y - x) % g) <= 1 for x, y, g in zip(c, z, bins))
            }
            if neighbors:
                hist[len(neighbors)] += 1
                assert all(reduce(image, t) == coset for t in neighbors)
                classes[coset][0] += 1
                classes[coset][1].update(neighbors)
    max_pop, union = max(classes.values(), key=lambda v: v[0])
    assert len(union) <= 1 << len(image)
    return bins, len(image), dict(sorted(hist.items())), max_pop, len(union)


def ledger():
    lam = 3.295845387444707
    gamma = log2(lam) - 1
    k = (64 - 8 * gamma) / 7
    q0 = 34 - k - 4 * gamma
    P = 30 + q0
    h = 64 - k
    w = 34 + 3 * k
    d = w - h
    t = 10 - k
    eps = log(4) / (5 * log(10))
    delta = 54 - P
    H = q0 - 10 - d
    worst_x = (3 * H + delta - 21) / 5
    kworst = (30 - worst_x - delta) / 3
    print("k q P h w d", *[f"{v:.8f}" for v in (k, q0, P, h, w, d)])
    print(
        "rational product worst x y time",
        *[f"{v:.8f}" for v in (worst_x, H - worst_x, 64 - kworst)],
    )
    print(
        "partial-call floors",
        *[
            f"{v:.8f}"
            for v in (
                w - k * eps,
                64 - k + gamma * t - eps * t,
                64 - k + gamma * t + d - t - k * eps,
            )
        ],
    )
    floor = 0
    fib = 1
    for r in range(1, 29):
        floor, fib = fib, floor + fib
        if r >= 22:
            print("density", r, fib, [(s, (1 << (r - 1)) // (s**3) - fib) for s in (4, 5, 6)])


if __name__ == "__main__":
    certs = json.loads((WAVES / "xsetseed_astra_w5_sparse" / "smoothing.json").read_text())
    for c in certs:
        if c["n"] in (14, 15, 16, 18, 20, 22):
            print(
                "chart",
                c["n"],
                c["k"],
                c["q"],
                *census(c["n"], c["k"], c["q"], c["inverse"]),
                flush=True,
            )
    ledger()
