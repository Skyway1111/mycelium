"""Exact Walsh spectra and overlap threshold for two extra binary measurements."""

from fractions import Fraction as F
from functools import cache
from itertools import combinations, pairwise, product
from math import comb, log2, prod

import numpy as np


def rank(words):
    basis = {}
    for v in words:
        while v:
            i = v.bit_length()
            if i not in basis:
                basis[i] = v
                break
            v ^= basis[i]
    return len(basis)


def rows(z, t):
    a = [0] * t
    for i, (u, v) in enumerate(combinations(range(t), 2)):
        if z >> i & 1:
            a[u] ^= 1 << v
            a[v] ^= 1 << u
    return a


def walsh(a):
    a = np.array(a, dtype=np.int64)
    for i in range(a.size.bit_length() - 1):
        block = a.reshape(-1, 2, 1 << i)
        lo = block[:, 0].copy()
        block[:, 0] = lo + block[:, 1]
        block[:, 1] = lo - block[:, 1]
    return a


@cache
def nullprob(t, k, nullity):
    """Normalized transform of the exact-nullity indicator at bivector rank 2k."""
    if nullity < 0 or nullity > t or (nullity - t) % 2:
        return F(0)
    if t == 0:
        return F(nullity == 0)
    h = F(1, 2 ** (t - 1))
    if k:
        return h * (
            nullprob(t - 1, k - 1, nullity - 1) - nullprob(t - 2, k - 1, nullity)
        )
    value = h * nullprob(t - 1, 0, nullity - 1)
    if t >= 2:
        value += (1 - h) * nullprob(t - 2, 0, nullity)
    return value


def coeff(t, d, k):
    s = d * (2 * t - d - 1) // 2
    if d == 0:
        return nullprob(t, k, 0) + F(3, 8) * nullprob(t, k, 2)
    return (-1 if d == 1 else 1) * nullprob(t - d, k, 2 - d) / (8 * 2**s)


def qbin(n, k):
    return prod((F(2**n - 2**i, 2**k - 2**i) for i in range(k)), start=F(1))


def pop(t, d, k):
    h = t - d
    count = qbin(2, d) * prod(2**t - 2**i for i in range(d))
    lift = 2 ** (d * (2 * t - d - 1) // 2)
    nonsingular = 2 ** comb(2 * k, 2) * prod(
        1 - F(1, 2 ** (2 * i - 1)) for i in range(1, k + 1)
    )
    return count * lift * qbin(h, 2 * k) * nonsingular


def check_dimension(t):
    m, labels = comb(t, 2), []
    number = 1 << (m + 2 * t)
    f = np.zeros(number, dtype=np.int64)
    for u, v in product(range(1 << t), repeat=2):
        d = rank([u, v])
        # Pair the bivector with all covectors annihilating the row span of W.
        perp = [
            a
            for a in range(1 << t)
            if not ((a & u).bit_count() % 2 or (a & v).bit_count() % 2)
        ]
        for z in range(1 << m):
            a = rows(z, t)
            f[z + (u << m) + (v << (m + t))] = rank([*a, u, v]) == t
            contracted = []
            for c in perp:
                image = sum(((row & c).bit_count() % 2) << i for i, row in enumerate(a))
                contracted.append(
                    sum(((image & b).bit_count() % 2) << j for j, b in enumerate(perp))
                )
            k = rank(contracted) // 2
            labels.append((z + (u << m) + (v << (m + t)), d, k))
    h = walsh(f)
    counts = {}
    for i, d, k in labels:
        counts[d, k] = counts.get((d, k), 0) + 1
        assert h[i] == number * coeff(t, d, k)
    for (d, k), count in counts.items():
        assert count == pop(t, d, k)
    print(
        "dimension",
        t,
        "checked coefficients",
        number,
        "accepted matrices",
        int(f.sum()),
    )


def product_bounds(y):
    p = prod(1 - y / 4**i for i in range(32))
    return p * (1 - F(4, 3) * y / 4**32), p


def ln_bounds(x):
    z = (x - 1) / (x + 1)
    a = 2 * sum(z ** (2 * i + 1) / (2 * i + 1) for i in range(36))
    return a, a + 2 * z**73 / (73 * (1 - z * z))


def crossing():
    ol, oh = product_bounds(F(1, 2))
    lo, hi = F(1), F(2)
    for _ in range(48):
        x = (lo + hi) / 2
        pl, ph = product_bounds(x / 2)
        if F(3, 4) * (3 - x) * oh**2 < pl:
            lo = x
        else:
            assert F(3, 4) * (3 - x) * ol**2 > ph
            hi = x
    l2, u2 = ln_bounds(F(2))
    lower, upper = l2 / ln_bounds(hi)[1], u2 / ln_bounds(lo)[0]
    print("critical x and c", float(lo), float(hi), float(lower), float(upper))
    assert F(17844922, 10**7) < lower < upper < F(17844923, 10**7)


def finite_margin():
    t, j = 128, 432
    total = F(0)
    for d in range(3):
        for k in range(18):
            a = abs(coeff(t, d, k))
            if not a:
                continue
            exponent = 2 * (log2(a.denominator) - log2(a.numerator)) / (j + 1)
            lower = F(int(2**exponent * 2**20), 2**20)
            while lower ** (j + 1) * a * a > 1:
                lower -= F(1, 2**20)
            assert lower ** (j + 1) * a * a <= 1
            total += pop(t, d, k) * a * a * lower
    assert total > F(101566, 100000)
    print("finite truncated spectral sum, t, j, lower", t, j, float(total))


def physical_pairs():
    t = 2
    letters = {}
    for z, u, v in product(range(2), range(4), range(4)):
        a = rows(z, t)
        words = [[], []]
        for x in range(1, 1 << t):
            bx = sum(((y & x).bit_count() % 2) << i for i, y in enumerate(a))
            symbol = (
                bx
                + (((u & x).bit_count() % 2) << t)
                + (((v & x).bit_count() % 2) << (t + 1))
            )
            for candidate in range(1 << (t + 2)):
                if (candidate & x).bit_count() % 2:
                    continue
                for side in range(2):
                    word = 0 if candidate == symbol else side + 1
                    words[side].extend((side, word & 1, word >> 1))
        letters[z, u, v] = words
    pairs = 0
    for (z, u, v), (y, h, k) in product(letters, repeat=2):
        left, right = letters[z, u, v][0], letters[y, h, k][1]
        matches = [a == b for a, b in zip(left, right)]
        actual = not any(a and b for a, b in pairwise(matches))
        assert actual == (rank([*rows(z ^ y, t), u ^ h, v ^ k]) == t)
        pairs += 1
    print("physical encoded pairs", pairs)


if __name__ == "__main__":
    for dimension in (2, 4):
        check_dimension(dimension)
    crossing()
    finite_margin()
    physical_pairs()
