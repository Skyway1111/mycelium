"""Exact Walsh spectra of alternating-matrix tests and the limiting overlap threshold."""

from fractions import Fraction as F
from itertools import combinations
from math import prod
from pathlib import Path
import sys

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "xsetseed_astra_w10_frontier")
)
from sparse_four import walsh


def rank(bits, pairs, m):
    rows = [0] * m
    for i, (u, v) in enumerate(pairs):
        if bits >> i & 1:
            rows[u] ^= 1 << v
            rows[v] ^= 1 << u
    basis = {}
    for v in rows:
        while v:
            i = v.bit_length()
            if i not in basis:
                basis[i] = v
                break
            v ^= basis[i]
    return len(basis)


def odd(d):
    return prod((1 - F(1, 2 ** (2 * i - 1)) for i in range(1, d + 1)), start=F(1))


def spec(d, k):
    return (-1) ** k * odd(d - k) / 2 ** (k * (2 * d - k))


def pop(d, k):
    subspaces = prod(
        F(2 ** (2 * d - i) - 1, 2 ** (2 * k - i) - 1) for i in range(2 * k)
    )
    return subspaces * 2 ** (k * (2 * k - 1)) * odd(k)


def bounds(x, factors):
    partial = prod(1 - x / 4**i for i in range(factors))
    return partial * (1 - 4 * x / (3 * 4**factors)), partial


def ln(x):
    z = (x - 1) / (x + 1)
    assert 0 <= z < 1
    s = 2 * sum(z ** (2 * i + 1) / (2 * i + 1) for i in range(30))
    return s, s + 2 * z**61 / (61 * (1 - z * z))


def certificate():
    l, u = (F(v, 10**10) for v in (7676331168, 7676331169))
    ol, ou = bounds(F(1, 2), 30)
    assert bounds(l, 30)[0] > ou * ou and bounds(u, 30)[1] < ol * ol
    lo, hi = ln(F(2))
    assert lo / ln(2 * u)[1] > F(1616844000, 10**9)
    assert hi / ln(2 * l)[0] < F(1616844002, 10**9)
    from math import log2

    d, j = 192, 1176
    total = F(0)
    for k in range(13):
        a = abs(spec(d, k))
        power = 2 * (log2(a.denominator) - log2(a.numerator)) / (j + 1)
        lower = F(int(2**power * 2**20), 2**20)
        while lower ** (j + 1) * a * a > 1:
            lower -= F(1, 2**20)
        assert lower ** (j + 1) * a * a <= 1
        total += pop(d, k) * a * a * lower
    print("finite spectral sum", d, j, "ranks 0..12, lower", float(total))
    assert total > F(101890, 100000)


if __name__ == "__main__":
    for d in (1, 2, 3):
        m = 2 * d
        pairs = list(combinations(range(m), 2))
        n = 1 << len(pairs)
        ranks = np.array([rank(z, pairs, m) // 2 for z in range(n)])
        f = walsh((ranks == d).astype(np.int64))
        for k in range(d + 1):
            assert (ranks == k).sum() == pop(d, k)
            assert np.all(f[ranks == k] == int(n * spec(d, k)))
        print("matrix dimension, frequencies", m, n)
    certificate()
