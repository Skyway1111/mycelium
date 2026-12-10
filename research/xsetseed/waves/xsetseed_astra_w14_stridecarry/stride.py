"""Finite cyclic progression cells, carry anti-concentration, and actual fiber joins."""

import sys
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import log2
from pathlib import Path
from random import Random

from overlap import ln_bounds

WAVES = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WAVES / "xsetseed_astra_w13_activeedge"))
import active


def progression(mod, rays, radii, stretch):
    points = {0}
    for ray, radius in zip(rays, radii):
        terms = {ray * t % mod for t in range(-stretch * radius, stretch * radius + 1)}
        points = {(x + y) % mod for x in points for y in terms}
    return points


def cells(mod, rays, radii):
    # A maximal packing of translates of P. Its doubled translates cover the group.
    double = progression(mod, rays, radii, 2)
    five = progression(mod, rays, radii, 5)
    owner = [-1] * mod
    centers = []
    for t in range(mod):
        if owner[t] >= 0:
            continue
        centers.append(t)
        for delta in double:
            pos = (t + delta) % mod
            if owner[pos] < 0:
                owner[pos] = t
    neighbors = {t: [z for z in centers if (z - t) % mod in five] for t in centers}
    return lambda x: owner[x % mod], neighbors.__getitem__


def cell_audit():
    rng = Random(1944)
    pairs = 0
    for bits in range(3, 9):
        mod = 1 << bits
        for dimension in range(1, 5):
            rays = [1] + [rng.randrange(1, mod) for _ in range(dimension - 1)]
            radii = [rng.randrange(1, 3) for _ in rays]
            a, n = cells(mod, rays, radii)
            one = progression(mod, rays, radii, 1)
            nine = progression(mod, rays, radii, 9)
            for x, y in product(range(mod), repeat=2):
                wanted = (y - x) % mod in one
                found = a(y) in n(a(x))
                assert not wanted or found
                assert not found or (y - x) % mod in nine
                pairs += 1
    print("cell containment comparisons", pairs)


def block_hist(b, g, h, c, e):
    mod = 1 << b
    return Counter(
        ((((u + g + c) % mod) ^ ((v + h + e) % mod)) - (u ^ v)) % mod
        for u, v in product(range(mod), repeat=2)
    )


def block_audit():
    for length in range(1, 9):
        mask = (1 << length) - 1
        depth = [
            min(length, ((x + 1) & (-x - 1)).bit_length()) for x in range(mask + 1)
        ]
        total = sum(1 << max(a, b) for a in depth for b in depth)
        assert F(total, 1 << (2 * length)) == 2 * length - 1 + F(2, 1 << length)
    count = 0
    for b in range(2, 5):
        half = 1 << (b - 1)
        for g, h, c, e in product(range(2 * half), range(2 * half), range(2), range(2)):
            hist = block_hist(b, g, h, c, e)
            assert (len(hist) == 1) == ((g + c) % half == (h + e) % half == 0)
            count += 1
    for b in (3, 4, 6, 8):
        mod = 1 << b
        g = sum(1 << i for i in range(0, b, 2))
        peak = max(
            max(block_hist(b, x, y, c, e).values())
            for x, y, c, e in product(
                (g, mod - 1 - g), (g, mod - 1 - g), range(2), range(2)
            )
        )
        print("alternating", b, "max atom", F(peak, mod**2))
    import json
    from itertools import cycle, islice

    prior = json.loads(
        (WAVES / "xsetseed_astra_w4_ylang" / "carry_exact.json").read_text()
    )
    parent = {k: (i, j) for i, j, k in prior["producers"]}
    layers = prior["initial_layers"]
    layers.append(
        [
            [4 * x + 2 * y + 3 * z for x, y, z in zip(a, b, d)]
            for a, b, d in zip(layers[0], layers[1], layers[3])
        ]
    )
    node = 8
    period = []
    for _ in range(4):
        child = node
        node, digit = parent[child]
        period.append(digit)
        g, h = divmod(digit, 2)
        for mask in range(16):
            out = [0] * 4
            for c, e, x, y in product(range(2), repeat=4):
                if mask >> (2 * c + e) & 1:
                    a, b = x + g + c, y + h + e
                    out[(x ^ y) + 2 * ((a ^ b) & 1)] |= 1 << (2 * (a // 2) + b // 2)
            for depth in range(4):
                assert (
                    sum(layers[depth][node][s] for s in out)
                    == layers[depth + 1][child][mask]
                )
    assert node == 8 and period == [3, 1, 0, 2]
    histograms = []
    for i in range(4):
        digits = list(islice(cycle(period), i, i + 8))
        g = sum((d >> 1) << k for k, d in enumerate(digits))
        h = sum((d & 1) << k for k, d in enumerate(digits))
        for c, e in product(range(2), repeat=2):
            histograms.append(max(block_hist(8, g, h, c, e).values()))
    print("lambda-period 8-bit max atom", F(max(histograms), 2**16))
    print("deterministic classification", count)


def joins():
    # Wave 13's verifier builds the cover, traverses the physical affine fiber and
    # independently scans all seeds. Replace only its secondary grid by these cells.
    original = active.grid
    totals = [0] * 7
    seeds = 0
    try:
        for n, k, q, den, u, v in (
            (12, 1, 4, 7, 1, 2),
            (14, 1, 5, 7, 1, 2),
            (16, 2, 6, 13, 3, 1),
        ):
            _, _, inv, *_ = active.line(n, den, u, v)

            def grid(mod, rays, radii, secondary_mod=1 << q):
                return (
                    cells(mod, rays, radii)
                    if mod == secondary_mod
                    else original(mod, rays, radii)
                )

            active.grid = grid
            for i, kind in enumerate(("shared", "singular", "dense")):
                period = (2, 4, 5)[i]
                word = (1, 3, 9)[i]
                stride = sum(((word >> (j % period)) & 1) << j for j in range(n))
                row = active.check(n, k, q, inv, stride, kind, 780 + n + i)
                seeds += 1 << n
                totals = [a + b for a, b in zip(totals, row[4:])]
    finally:
        active.grid = original
    print(
        "physical seeds, cover sum/wedges/probes/triangles/active/leaves/solutions",
        seeds,
        totals,
    )


def run_budget():
    lo, hi = 3.0, 4.0
    for _ in range(50):
        x = (lo + hi) / 2
        if x**4 - 3 * x**3 - 2 * x - 4 > 0:
            hi = x
        else:
            lo = x
    gamma = log2(x) - 1
    l2, h2 = ln_bounds(F(2))

    def log_bounds(x):
        e = x.numerator.bit_length() - x.denominator.bit_length()
        if x < 2**e:
            e -= 1
        l, h = ln_bounds(x / 2**e)
        return e + l / h2, e + h / l2

    low, high = F(3), F(4)
    for _ in range(48):
        mid = (low + high) / 2
        if mid**4 > 3 * mid**3 + 2 * mid + 4:
            high = mid
        else:
            low = mid
    gl = log_bounds(low / 2)[0]
    gu = log_bounds(high / 2)[1]
    rounded = {286: 56498434, 300: 56470683, 512: 56230072, 1024: 56049423}
    for length in (286, 300, 512, 1024):
        a = log2(6 * (1 + length)) / length
        b = log2(38 * (1 + length)) / length
        z = 5 * a + b
        q = (178 - 24 * gamma - 4 * z) / (7 - z)
        k = 34 - q - 4 * gamma + (q - 4) * a
        val = max(
            64 - k + (q - 4) * a,
            30 + q + 4 * gamma,
            38 + 5 * k - q + (q - 4) * b,
            2 * q + (q - 4) * log2(1 + length) / length,
        )
        au = log_bounds(F(6 * (1 + length)))[1] / length
        bu = log_bounds(F(38 * (1 + length)))[1] / length
        zu = 5 * au + bu
        # q=4+(150-24 gamma)/(7-z) is monotone in both interval endpoints.
        qu = 4 + (150 - 24 * gl) / (7 - zu)
        assert 30 + qu + 4 * gu < F(rounded[length], 10**6)
        assert 2 * qu + (qu - 4) * log_bounds(F(1 + length))[1] / length < F(
            rounded[length], 10**6
        )
        assert val < 56.5
        print("mean joint run length, k, q, time exponent", length, k, q, val)


if __name__ == "__main__":
    cell_audit()
    block_audit()
    joins()
    run_budget()
