"""Exact integer certificates for alternating carry and the matrix-product accounting."""
from fractions import Fraction
from itertools import combinations, permutations, product
from math import floor, gcd, log2

import numpy as np


def walsh(values):
    transformed = values.copy()
    width = 1
    while width < len(values):
        blocks = transformed.reshape(-1, 2, width)
        left = blocks[:, 0, :].copy()
        blocks[:, 0, :] += blocks[:, 1, :]
        blocks[:, 1, :] = left - blocks[:, 1, :]
        width *= 2
    return transformed


def finite(r):
    n = 1 << (r - 1)
    zeros = np.arange(n, dtype=np.int32)
    allowed = (zeros & (zeros >> 1)) == 0
    spectrum = walsh(allowed.astype(np.int32))
    scale = 256 if r == 14 else 1
    z = scale * np.sign(spectrum)
    if r == 14:
        off_indices = np.flatnonzero(~allowed)
        for _ in range(40):
            h = walsh(z)
            worst = off_indices[np.argsort(h[off_indices], kind="stable")[:4]]
            slope = allowed.astype(np.int32)
            slope[allowed & (h < 0)] += 9
            slope[worst[h[worst] < 0]] += 6
            z = np.clip(z + walsh(slope), -scale, scale)
    h = walsh(z)
    assert int(np.max(np.abs(z))) <= scale
    edge_sum = int(h[allowed].sum(dtype=np.int64))
    edge_loss = int(np.maximum(-h[allowed], 0).sum(dtype=np.int64))
    costs = np.sort(np.maximum(-h[~allowed], 0))[::-1]
    gap = edge_sum - 9 * edge_loss - 10 * n * scale - 6 * int(costs[:4].sum())
    bound = Fraction(0)
    if gap > 0:
        partial = np.cumsum(3 * costs[4:], dtype=np.int64)
        i = int(np.searchsorted(partial, gap))
        before = int(partial[i-1]) if i else 0
        bound = i + Fraction(gap - before, 3 * int(costs[4+i]))
    degree = int(allowed.sum())
    return degree, edge_sum, edge_loss, int(costs[:4].sum()), bound


def universal_bit(x, y, size, allowed):
    left = right = 0
    for test in range(size):
        a = 0 if x == test else 1
        b = 0 if not allowed(test, y) else 2
        left |= a << (3 * test + 1)
        right |= (1 | (b << 1)) << (3 * test)
    return left ^ right


def allowed_discrepancy(d, width):
    zeros = ((1 << width) - 1) ^ d
    return (d & 1) != 0 and (zeros & (zeros >> 1)) == 0


def gadgets():
    for bits in (2, 4, 6):
        size = 1 << bits
        small_mask = (1 << (bits // 2)) - 1
        def bent(x, y):
            v = x ^ y
            return ((v & small_mask) & (v >> (bits // 2))).bit_count() % 2 == 0
        mask = np.array([bent(x, 0) for x in range(size)], dtype=np.int32)
        norm = Fraction(int(np.abs(walsh(mask)).sum()), size)
        assert norm == Fraction(1 + (1 << (bits // 2)), 2)
        for x, y in product(range(size), repeat=2):
            d = universal_bit(x, y, size, bent)
            assert allowed_discrepancy(d, 3 * size) == bent(x, y)
        print("bent", size, "width", 3*size, "norm", norm)
    for m in range(1, 5):
        # Meet at one middle symbol per position, alternating which side lists neighbors.
        words = list(product(range(4), repeat=m))
        def features(w, side):
            palettes = [([letter] if i % 2 == side else [v for v in range(4) if v != letter])
                        for i, letter in enumerate(w)]
            return set(product(*palettes))
        ls = [features(w, 0) for w in words]
        rs = [features(w, 1) for w in words]
        for x, a in zip(words, ls):
            for y, b in zip(words, rs):
                assert len(a & b) == int(all(i != j for i, j in zip(x, y)))
        print("crown midpoint", m, len(ls[0]), len(rs[0]))


def line_filters():
    # An exact row optimization for the Wave 9 squared-line formula on carry tags.
    for bits in (4, 6):
        size = 1 << bits
        side = 1 << (bits//2)
        points = [(z % side+1, z//side+1) for z in range(size)]
        lines = set()
        for (x,y), (u,v) in combinations(points, 2):
            a, b = y-v, u-x
            divisor = gcd(a,b) * (-1 if (a,b) < (0,0) else 1)
            a, b = a//divisor, b//divisor
            lines.add((a, b, -a*x-b*y))
        raw = []
        for a,b,c in lines:
            zeros = sum(1 << j for j,(x,y) in enumerate(points) if a*x+b*y+c == 0)
            raw.append((zeros.bit_count(), zeros, bool(a and b and c)))
        raw.sort(reverse=True)
        masks = [d for d in range(size) if not (d & (d >> 1))]
        best = [size*size, size*size]
        for perm in permutations(range(bits)):
            shifted = [sum(((d >> i) & 1) << p for i,p in enumerate(perm)) for d in masks]
            removed = [0, 0]
            for row in range(size):
                active = sum(1 << (row ^ d) for d in shifted)
                # Any individual point admits an oblique singleton line with all coefficients nonzero.
                single = int(len(shifted) < size)
                removed[0] += next((n for n,z,_ in raw if not active & z), single)
                removed[1] += next((n for n,z,oblique in raw if oblique and not active & z), single)
            best = [min(prev, size*size-del_count) for prev,del_count in zip(best,removed)]
        print('six-feature squared line, unrestricted and oblique', bits,
              *(str(Fraction(remaining,2*size*size)) for remaining in best))


def monomials():
    # Full ternary-coefficient sweep of all 8 multilinear monomials in three bits.
    masks = range(8)
    checked = 0
    for other in product((-1, 0, 1), repeat=7):
        coefficients = (1, *other)
        support = sum(value != 0 for value in coefficients)
        nonzero = sum(sum(coefficients[s] for s in masks if s & x == s) != 0 for x in masks)
        assert nonzero * support >= 8
        checked += 1
    print("monomial uncertainty", checked)


def scan():
    # All exponents in n/64 units. Bracket lambda with exact rational polynomial signs.
    poly = lambda x: x**4 - 3*x**3 - 2*x - 4
    lo = Fraction(3295845387444, 10**12)
    hi = lo + Fraction(1, 10**12)
    assert poly(lo) < 0 < poly(hi)
    gamma = log2((float(lo) + float(hi)) / 2) - 1
    k = (64 - 8*gamma)/7
    q = 34-k-4*gamma
    for label, k, q in (("balanced", k, q), ("literal", 7.5, 23)):
        p = 30 + q
        b, c = p-k, q-k
        w = min(b+c, 34+3*k)
        cells = w-2*k
        x = w-k
        print(label, "k q w", *(f"{v:.6f}" for v in (k, q, w)))
        for orientation, wanted, inner in (("AB", x, c), ("AC", x, b), ("BC", b, cells)):
            print(orientation, "wanted inner exponent floor", *(f"{v:.6f}" for v in
                  (wanted, inner, (wanted+inner)/(1+.1204))))
        print("short inverse guard for anchor exponent", f"{q-10-(34+3*k-(64-k)):.6f}")


if __name__ == '__main__':
    print("r degree permitted_by_density_at_4_5_6 edge_pairing edge_loss top4 lower_mean_triples")
    for r in range(9, 25):
        degree, a, e, b, bound = finite(r)
        possible = [s for s in (4, 5, 6) if 2*s**3*degree < 1 << r]
        print(r, degree, ','.join(map(str, possible)) or '-', a, e, b, str(bound), floor(1000*bound)/1000)
    a, b = 1, 1
    first = {}
    for r in range(1, 33):
        for s in (3, 4, 5, 6):
            if s not in first and 2*s**3*b < 1 << r:
                first[s] = r
        a, b = b, a+b
    assert first == {3:18, 4:22, 5:25, 6:28}
    print("first density openings", first)
    gadgets()
    line_filters()
    monomials()
    scan()
