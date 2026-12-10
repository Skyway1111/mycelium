"""Exact finite witnesses for the sparse-factor carry report (Python 3)."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import comb


def fwht(a):
    half = 1
    while half < len(a):
        for start in range(0, len(a), 2 * half):
            for i in range(start, start + half):
                a[i], a[i + half] = a[i] + a[i + half], a[i] - a[i + half]
        half *= 2


def carry(r, tune=False):
    n = 1 << (r - 1)
    allowed = [not ((z := i ^ (n - 1)) & (z >> 1)) for i in range(n)]
    spectrum = list(map(int, allowed))
    fwht(spectrum)
    dual = [(a > 0) - (a < 0) for a in spectrum]
    if tune:
        assert r == 11
        plus = (178,204,213,215,250,308,390,413,415,561,563,693,695,817,819)
        minus = (209,211,409,411,438,565,567,689,691,821)
        for sign, indices in ((1, plus), (-1, minus)):
            for i in indices:
                assert dual[i] == 0
                dual[i] = sign
    fwht(dual)
    nuclear = sum(map(abs, spectrum))
    assert sum(v for v, good in zip(dual, allowed) if good) == nuclear
    # Distinct columns iff the nonzero frequency indices span the suffix.
    basis = {}
    for i, value in enumerate(spectrum):
        if value:
            while i and (p := i.bit_length()) in basis:
                i ^= basis[p]
            if i:
                basis[i.bit_length()] = i
    assert len(basis) == r - 1
    edge_loss = sum(-v for v, good in zip(dual, allowed) if good and v < 0)
    off_loss = max(-v for v, good in zip(dual, allowed) if not good)
    top_losses = sorted((-v for v, good in zip(dual, allowed) if not good), reverse=True)
    # Each row has at most two leaking off-support positions.
    lower = nuclear - 5 * edge_loss - 3 * sum(top_losses[:2])
    return r, n, sum(allowed), nuclear, edge_loss, off_loss, lower


def proxy(terms):
    buckets = Counter()
    for t in terms:
        buckets[abs(t)] += 1 if t > 0 else -1
    return Fraction(sum(buckets.values()) + sum(i*i for i in buckets.values()), 2)


def check_proxy():
    for j in range(1, 4):
        for terms in product((*range(-12, 0), *range(1, 13)), repeat=j):
            val = proxy(terms)
            if sum(terms) > 0:
                assert 1 <= val <= 6
            elif sum(terms) == 0:
                assert val == 0 if j < 3 else 0 <= val <= 3
    print("phase proxy, all signed terms of magnitude 1..12 verified")


def cones():
    # Moment-curve faces have a support plane precisely when all the other
    # moment parameters have the same sign in the vanishing polynomial.
    for dimension in (3, 4):
        for n in (6, 10, 16):
            facets = []
            for subset in combinations(range(n), dimension):
                signs = {sum(i > j for i in subset) % 2
                         for j in range(n) if j not in subset}
                if len(signs) == 1:
                    facets.append(subset)
            want = 2 * n - 4 if dimension == 3 else n * (n - 3) // 2
            assert len(facets) == want
            print("cyclic", dimension, n, len(facets), "incidences", dimension * want)


def incidences(q):
    lines = [(a,b) for a in range(1,q+1) for b in range(1,q*q+1)]
    points = [(x,y) for x in range(1,q+1) for y in range(1,2*q*q+1)]
    degree = Counter()
    columns = []
    for a,b in lines:
        adj = {x * (2*q*q+1) + a*x+b for x in range(1,q+1)}
        columns.append(adj)
        degree.update(adj)
        for x,y in points:
            u = (x*x, x*y, y*y, x, y, 1)
            v = (a*a, -2*a, 1, 2*a*b, -2*b, b*b)
            assert sum(i*j for i,j in zip(u,v)) == (a*x+b-y)**2
    assert sum(degree.values()) == q**4 and max(degree.values()) <= q
    trace4 = len(lines) * q*q + sum(k*(k-1) for k in degree.values())
    if q <= 4:
        assert trace4 == sum(len(l & m)**2 for l in columns for m in columns)
    assert trace4 <= 3*q**5
    print("grid", q, len(points), len(lines), q**4, trace4)


def counts():
    for n, s in ((64, 3), (256, 4), (4096, 3)):
        # Bit-lengths give a rigorous ceiling for log_2 of the product.
        slots = 2*n*s
        log_supports = slots * ((n*s+1)-1).bit_length()
        patterns = comb(2*n*n+slots, slots)
        print("pattern bits upper", n, s, log_supports + patterns.bit_length(),
              "all", n*n)


def constructions():
    def sparse_dot(left, right):
        return sum(v * right.get(i, 0) for i, v in left.items())

    def letter_row(word, right):
        features = {(): 1}
        for a in word:
            features = {key + (j,): val * weight for key, val in features.items()
                        for j, weight in ((-1,1), (a,-1 if right else 1))}
        return features

    for m in range(1, 4):
        words = list(product(range(4), repeat=m))
        rows = [letter_row(w, False) for w in words]
        cols = [letter_row(w, True) for w in words]
        for x, row in zip(words, rows):
            for y, col in zip(words, cols):
                allowed = all(a != b for a,b in zip(x,y))
                assert sparse_dot(row, col) == allowed
                val = 1
                for a,b in zip(x,y):
                    val *= a*a - 2*a*b + b*b
                assert bool(val) == allowed
        print("letters, m / signed sparse / Vandermonde dictionary", m, 2**m, 3**m)

    for r in range(9,17):
        full = (1 << r) - 1
        true = positive = 0
        for d in range(1 << r):
            zeros = full ^ d
            good = d & 1 and not (zeros & (zeros >> 1))
            keep = bool(d & 1 and (d >> 1) & 3 and (d >> 3) & 3)
            assert not good or keep
            true += bool(good)
            positive += keep
        assert positive*32 == 9*(1 << r)
        print("four-feature two-window superset", r, true, positive)


if __name__ == "__main__":
    print("r N masks nuclear negative_edge max_negative_off proxy_lower_num")
    for r in range(9, 17):
        print(*carry(r))
    check_proxy()
    cones()
    for q in (2, 4, 8):
        incidences(q)
    counts()
    print("tuned width 11", *carry(11, tune=True))
    constructions()
