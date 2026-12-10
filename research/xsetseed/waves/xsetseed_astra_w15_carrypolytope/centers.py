"""Conditional collision certificates for the actual surviving short quotient digit."""

from collections import Counter
from itertools import product
from random import Random

import numpy as np


def local(bits):
    size = 1 << bits
    mask = size - 1
    base = sum(1 << i for i in range(0, bits, 2))
    shifts = sorted({(v + c) & mask for v, c in product((base, mask ^ base), range(2))})
    x = np.arange(size)[None, :]
    v = x.T
    best = 0
    for g, h in product(shifts, repeat=2):
        table = (((x ^ v) + g) & mask) ^ ((v + h) & mask)
        moment = 0
        for d in range(size):
            delta = (np.roll(table, -d, axis=1) - table) & mask
            counts = np.bincount(delta.ravel(), minlength=size)
            moment += int(counts @ counts)
        best = max(best, moment)
    print(
        "block, cases, maximum collision numerator, denominator",
        bits,
        len(shifts) ** 2,
        best,
        size**5,
    )
    return best, size**5


def physical(h, k, q, attempts=80, postpone=False):
    n, a, b, j = 64 * h, 30 * h, 27 * h, 10 * h
    if postpone:
        j = k
    bottom = 10 * h - k if postpone else 7 * h
    width = 3 * h
    mod = 1 << n
    mask = mod - 1
    span = (1 << width) - 1
    ell = 10 * h - k
    p = a + q
    extra = 27 * h + j + k + 1
    inv = 1 + (1 << j) + (1 << extra)
    K = pow(inv, -1, mod)
    G = mask // 3
    rng = Random(431 + h + k)

    def block(w, i):
        return (w >> i) & span

    def invax(y):
        return y ^ (y >> a) ^ (y >> (2 * a))

    def split_add(x, y, pos):
        return ((x % (1 << pos)) + (y % (1 << pos))) >> pos

    tests = 0
    for _ in range(attempts):
        keyword = rng.getrandbits(n)
        # Both modified windows have the same XOR mask, hence preserve the long quotient.
        can = lambda y: (
            (y ^ (((y >> ell) & ((1 << k) - 1)) * ((1 << ell) + (1 << (ell + b)))))
            % (1 << p)
        )
        common = can(keyword)
        phase = [rng.randrange(span + 1) for _ in range(12)]
        for u0 in phase:
            delta = (u0 ^ block(keyword, bottom)) << bottom
            y = keyword ^ delta ^ (delta << b)
            assert can(y) == common
            v = (inv * y) & mask
            if postpone:
                v = v % (1 << p) | ((inv * keyword) & mask & ~((1 << p) - 1))
                y = (K * v) & mask
            u = invax(v)
            shifted = (u + G) & mask
            z = shifted ^ (shifted >> a)
            short = (K * z) & mask
            # Clearing the q-bit short quotient's missing low window preserves this digit.
            short_key = (short & ~(((1 << k) - 1) << ell)) % (1 << q)
            s = bottom + j
            assert block(v, bottom) == u0
            assert (
                block(v, s) == (u0 + block(keyword, s) + split_add(y, y << j, s)) & span
            )
            for i in (bottom, s):
                pos = a + i
                lowmask = (1 << pos) - 1
                shifted_y = y << extra
                incoming = sum(z & lowmask for z in (y, y << j, shifted_y)) >> pos
                high = (
                    block(keyword, pos)
                    + block(keyword, pos - j)
                    + block(shifted_y, pos)
                    + incoming
                ) & span
                assert high == block(v, a + i)
                high ^= block(v, 2 * a + i)
                lo = block(v, i) ^ high
                zl = (lo + block(G, i) + split_add(u, G, i)) & span
                zh = (high + block(G, i + a) + split_add(u, G, i + a)) & span
                assert block(z, i) == zl ^ zh
            e = split_add(short, short << j, s)
            assert block(short_key, s) == (block(z, s) - block(z, bottom) - e) & span
            tests += 1
    return tests


def smoothing(q, j):
    h, k = 1, 8
    ell = 10 * h - k
    inv = 1 + (1 << j) + (1 << (27 * h + j + k + 1))
    word = 1 << (64 * h - k)
    radius = 2 * ((1 << (34 * h)) - 1)
    centers = sorted(
        (inv * ((x << (ell + 27 * h)) + (y << ell))) % word
        for x in range(1 << k)
        for y in range(1 << k)
    )
    gaps = [(centers[(i + 1) % len(centers)] - v) % word for i, v in enumerate(centers)]
    assert min(gaps) > radius
    mod = 1 << (37 * h - q)
    width = 1 << (34 * h - q)
    nums = 1 << (37 * h - q - k)
    events = Counter()
    count = 0
    for i in range(nums):
        start = (inv * i) % mod
        events[start] += 1
        events[(start + width) % mod] -= 1
        count += int(start + width >= mod)
    low = high = count
    for x in sorted(events):
        count += events[x]
        low, high = min(low, count), max(high, count)
    assert 2 * low * mod >= nums * width and high * mod <= 2 * nums * width
    print(
        "separated centers, minimum spacing, smoothed residues, min/max density counts",
        len(gaps),
        min(gaps),
        mod,
        low,
        high,
    )


def packings():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xsetseed_astra_w13_activeedge"))
    from packing import solve

    cuts = [(10, 1, 4), (12, 1, 4), (14, 2, 5)]
    for n, k, q in cuts + [(10, 1, 2), (14, 2, 3), (16, 2, 3)]:
        b = (27 * n + 32) // 64
        j = (10 * n + 32) // 64 if (n, k, q) in cuts else k
        inv = 1 + (1 << j) + (1 << (b + j + k + 1))
        solve(n, k, q, inv, ((1 << n) - 1) // 3)


if __name__ == "__main__":
    expected = {4: 491520, 6: 202063872, 8: 82670665728}
    for b, num in expected.items():
        assert local(b) == (num, 1 << (5 * b))
    print(
        "physical lifted words",
        sum(
            physical(h, k, 23 * h) for h in (1, 2, 3, 4) for k in (8 * h, 9 * h, 10 * h)
        ),
    )
    print(
        "complete-postponement lifted words",
        sum(physical(h, 33 * h // 4, 13 * h, postpone=True) for h in (1, 2, 3, 4)),
    )
    print(
        "mixed-packing lifted words",
        sum(physical(h, 43 * h // 5, 13 * h, postpone=True) for h in (1, 2, 3, 4)),
    )
    smoothing(23, 10)
    smoothing(13, 8)
    packings()
