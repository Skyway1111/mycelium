"""Collision entropy of raw periodic stride discrepancies, using exact integer transfers."""

from fractions import Fraction as F
from itertools import product
from math import comb

import numpy as np

from overlap import ln_bounds


def digit(g, h):
    a = [np.zeros((8, 8), dtype=np.int64) for _ in range(2)]
    for c, d, b, u, v in product(range(2), repeat=5):
        l, m = u + g + c, v + h + d
        before = u ^ v
        after = (l ^ m) & 1
        value = after - before - b
        a[value % 2][
            4 * c + 2 * d + b, 4 * (l // 2) + 2 * (m // 2) + int(value < 0)
        ] += 1
    return np.kron(a[0], a[0]) + np.kron(a[1], a[1])


def audit(digits, initial=(0, 0), rounds=40):
    period = len(digits)
    block = np.eye(64, dtype=np.int64)
    for g, h in digits:
        block = block @ digit(g, h)
    state = 4 * initial[0] + 2 * initial[1]
    root = 9 * state
    a = block.astype(object)
    if period == 2:
        start = 68
        polynomial = [262144, -549888, 327552, -59236, 4185, -118, 1]
    else:
        start = 4455
        polynomial = [
            -281474976710656,
            459050399563776,
            -240767863881728,
            43368386330624,
            -2764999213312,
            77308621600,
            -938669009,
            3823171,
            -5267,
            1,
        ]
    ones = np.ones(64, dtype=object)
    value = 0 * ones
    for coefficient in reversed(polynomial):
        value = a @ value + coefficient * ones
    assert not any(a @ value)
    shifted = [
        sum(
            c * comb(k, i) * start ** (k - i)
            for k, c in enumerate(polynomial)
            if k >= i
        )
        for i in range(len(polynomial))
    ]
    assert shifted[0] < 0 < sum(shifted) and min(shifted[1:]) > 0
    v = np.ones(len(a), dtype=object)
    for _ in range(rounds):
        v = a @ v
    w = a @ v
    assert v[root] > 0 and all(y == 0 for x, y in zip(v, w) if not x)
    ratios = [F(y, x) for y, x in zip(w, v) if x]
    lo, hi = min(ratios), max(ratios)
    assert start < lo <= hi < start + 1
    assert all(v[9 * i] > 0 for i in range(8))

    def binary_log(x):
        exponent = x.numerator.bit_length() - x.denominator.bit_length()
        if x < 2**exponent:
            exponent -= 1
        l, u = ln_bounds(x / 2**exponent)
        l2, u2 = ln_bounds(F(2))
        return exponent + l / u2, exponent + u / l2

    out = 4 - binary_log(hi)[1] / period, 4 - binary_log(lo)[0] / period
    bound = 95013399 if period == 2 else 96967288
    assert F(bound, 10**8) < out[0] <= out[1] < F(bound + 1, 10**8)
    print("periodic collision digits, entropy brackets", digits, tuple(map(float, out)))
    # Direct histograms include all exit states and multiplication by one at the end.
    for length in range(period, min(9, 3 * period) + 1, period):
        bits = [digits[i % period] for i in range(length)]
        g = sum(p << i for i, (p, q) in enumerate(bits)) + initial[0]
        h = sum(q << i for i, (p, q) in enumerate(bits)) + initial[1]
        mod = 1 << length
        hist = [0] * mod
        for u, v0 in product(range(mod), repeat=2):
            z = (((u + g) % mod) ^ ((v0 + h) % mod)) - (u ^ v0)
            hist[z % mod] += 1
        assert sum(x * x for x in hist) == int(
            np.linalg.matrix_power(a, length // period)[root].sum()
        )
    return lo, hi


if __name__ == "__main__":
    for pattern in (
        ((1, 1), (0, 0)),
        ((1, 0), (0, 1)),
        ((1, 1), (0, 1), (0, 0), (1, 0)),
    ):
        for shift in range(len(pattern)):
            audit(pattern[shift:] + pattern[:shift])
