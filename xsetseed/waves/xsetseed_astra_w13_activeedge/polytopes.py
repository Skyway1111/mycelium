"""Exact H4, E(120-cell), 24-cell and Ziegler projected-product incidence."""

from collections import Counter
from fractions import Fraction as F
from heapq import heapify, heappop, heappush
from itertools import combinations, permutations, product
from math import gcd, lcm

import numpy as np


def regular_spectrum(X, singles, pairs):
    """Check the minimal polynomial, multiplicities and both balanced SVD diagonals."""
    g = (X @ X.T).astype(object)
    eye = np.eye(len(X), dtype=object)
    where = [np.flatnonzero(c) for c in X.T]
    polynomial = eye.copy()
    for v, _ in singles:
        polynomial = (g - v * eye) @ polynomial
    for total, product, _ in pairs:
        polynomial = (g @ g - total * g + product * eye) @ polynomial
    assert not np.any(polynomial)
    exponents = len(singles) + 2 * len(pairs)
    powers = [[2, total] for total, _, _ in pairs]
    for i, (total, product, _) in enumerate(pairs):
        while len(powers[i]) <= exponents:
            powers[i].append(total * powers[i][-1] - product * powers[i][-2])
    power = eye
    for j in range(1, exponents + 1):
        column_diag = [sum(power[np.ix_(v, v)].flat) for v in where]
        assert len(set(column_diag)) == 1
        power = power @ g
        want = sum(mult * v**j for v, mult in singles) + sum(
            mult * terms[j] for (_, _, mult), terms in zip(pairs, powers)
        )
        assert power.trace() == want and len(set(power.diagonal())) == 1
    assert sum(v for _, v in singles) + 2 * sum(v for _, _, v in pairs) == len(X)


def density(name, X):
    X = np.asarray(X, dtype=np.int64)
    m, n = X.shape
    neighbors = [[m + int(j) for j in np.flatnonzero(row)] for row in X]
    neighbors += [list(np.flatnonzero(col)) for col in X.T]
    degrees = list(map(len, neighbors))
    queue = [(k, i) for i, k in enumerate(degrees)]
    heapify(queue)
    delta = 0
    while queue:
        k, i = heappop(queue)
        if k != degrees[i]:
            continue
        delta = max(delta, k)
        degrees[i] = -1
        for j in neighbors[i]:
            if degrees[j] >= 0:
                degrees[j] -= 1
                heappush(queue, (degrees[j], j))
    A = X if m >= n else X.T
    u, s, v = np.linalg.svd(A, full_matrices=False)
    W = np.rint((u @ v) * 2**24).astype(np.int64)
    gram = W.T @ W
    bound = int(np.max(np.abs(gram).sum(axis=1)))
    score = int(np.sum(A * W))
    certified = __import__("math").isqrt(score**2 * 10**6 // (m * n * bound))
    assert (
        certified
        >= {
            "24-cell": 1707,
            "600-cell": 1837,
            "E(120-cell)": 2004,
            "projection4": 1878,
            "projection6": 2016,
            "projection8": 2078,
        }[name]
    )
    print(
        name,
        "V F flags degeneracy",
        m,
        n,
        int(X.sum()),
        delta,
        "column sizes",
        dict(Counter(map(int, X.sum(axis=0)))),
        "nuclear",
        round(s.sum() / (m * n) ** 0.5, 8),
        "certified millesimals",
        certified,
        flush=True,
    )
    return X


def roots():
    # Pairs of coefficients in Z[phi], phi^2=1+phi. Euclidean norm squared four.
    z, one, g, h = (0, 0), (1, 0), (0, 1), (-1, 1)
    points = set()
    for i in range(4):
        for s in (-2, 2):
            v = [z] * 4
            v[i] = (s, 0)
            points.add(tuple(v))
    for signs in product((-1, 1), repeat=4):
        points.add(tuple((s, 0) for s in signs))
    for p in permutations(range(4)):
        if sum(p[i] > p[j] for i, j in combinations(range(4), 2)) % 2:
            continue
        for signs in product((-1, 1), repeat=3):
            row = [z, *((s * a, s * b) for s, (a, b) in zip(signs, (one, g, h)))]
            points.add(tuple(row[i] for i in p))
    return sorted(points)


def real_sign(a, b):
    # 2*(a+b*phi)=(2a+b)+b*sqrt(5).
    x = 2 * a + b
    if x * b >= 0:
        return (x + b > 0) - (x + b < 0)
    v = x * x - 5 * b * b
    return (1 if x > 0 else -1) * ((v > 0) - (v < 0))


def h4():
    pts = roots()
    assert len(pts) == 120
    A = np.array([[p[0] for p in row] for row in pts])
    B = np.array([[p[1] for p in row] for row in pts])
    a, b = A @ A.T + B @ B.T, A @ B.T + B @ A.T + B @ B.T
    dist = (a == 0) & (b == 2)
    assert np.all(np.diag(a) == 4) and np.all(np.diag(b) == 0)
    for i, j in combinations(range(120), 2):
        assert real_sign(-int(a[i, j]), 2 - int(b[i, j])) >= 0
    edges = [tuple(map(int, ij)) for ij in np.argwhere(np.triu(dist))]
    adj = [set(np.flatnonzero(row)) for row in dist]
    tetra = [
        (i, j, k, l)
        for i, j in edges
        for k in adj[i] & adj[j]
        if k > j
        for l in adj[i] & adj[j] & adj[k]
        if l > k
    ]
    assert len(edges) == 720 and len(tetra) == 600
    tris = Counter(t for cell in tetra for t in combinations(cell, 3))
    assert set(tris.values()) == {2}
    X = np.zeros((120, len(tetra)), dtype=int)
    for f, T in enumerate(tetra):
        X[list(T), f] = 1
        x, y = a[list(T)].sum(axis=0), b[list(T)].sum(axis=0)
        for v in range(120):
            assert real_sign(4 - int(x[v]), 6 - int(y[v])) == (v not in T)
    regular_spectrum(
        X,
        [(5, 16), (10, 36), (20, 25), (35, 16), (80, 1)],
        [(60, 400, 9), (70, 100, 4)],
    )
    density("600-cell", X)
    E = np.zeros((720, 720), dtype=int)
    for f, (i, j) in enumerate(edges):
        E[[i, j], f] = 1
        E[120:, f] = X[i] & X[j]
        around = [tetra[t] for t in np.flatnonzero(E[120:, f])]
        pairs = [set(T) - {i, j} for T in around]
        assert len(pairs) == 5 and len(set.union(*pairs)) == 5
        assert all(sum(bool(pair & other) for other in pairs) == 3 for pair in pairs)
    density("E(120-cell)", E)


def regular24():
    pts = np.array(
        [v for v in product((-1, 0, 1), repeat=4) if sum(x * x for x in v) == 2]
    )
    normals = np.array(
        [v for v in product((-2, -1, 0, 1, 2), repeat=4) if sum(x * x for x in v) == 4]
    )
    z = pts @ normals.T
    assert z.max() == 2
    X = (z == 2).astype(np.int64)
    regular_spectrum(X, [(0, 10), (4, 9), (18, 4), (36, 1)], [])
    density("24-cell", X)


def det(a, b):
    return a[0] * b[1] - a[1] * b[0]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def ints(v):
    den = lcm(*(x.denominator for x in v))
    z = tuple(int(x * den) for x in v)
    g = gcd(*z)
    return tuple(x // g for x in z)


def span_rank(rows):
    basis = {}
    for row in rows:
        v = list(map(F, row))
        for i in sorted(basis):
            if v[i]:
                c = v[i]
                v = [x - c * y for x, y in zip(v, basis[i])]
        for i, x in enumerate(v):
            if x:
                basis[i] = [y / x for y in v]
                break
    return len(basis)


def ziegler_rows(n, factors):
    eps = F(1, 10000)
    M = 10**18
    rows = []
    for k in range(factors):
        level = []
        for i in range(n):
            t = n - 2 - 2 * i
            if i == n - 1:
                v = (-eps, 0)
            elif i % 2:
                v = (eps * (1 - eps * t * t), eps * eps * t)
            else:
                v = (1 - eps * t * t, eps * t)
            w, u = (
                ((0, 1), (F(-31, 4), F(1, 2)))
                if i % 2 == 0
                else ((-3, F(-2, 3)), (9, F(-2, 3)))
            )
            coeff = [(0, 0)] * factors
            coeff[k] = v
            if k:
                coeff[k - 1] = w
            if k >= 2:
                coeff[k - 2] = u
            level.append(
                ints(
                    tuple(x for a in coeff for x in a) + (M**k * (eps if i % 2 else 1),)
                )
            )
        rows.append(level)
    return rows


def product_vertices(n, rows):
    vertices = [()]
    for k, level in enumerate(rows):
        new = []
        for p in vertices:
            rhs = [r[-1] - dot(r[: 2 * k], p) for r in level]
            for i in range(n):
                j = (i + 1) % n
                g, h = level[i][2 * k : 2 * k + 2], level[j][2 * k : 2 * k + 2]
                d = det(g, h)
                v = (
                    F(rhs[i] * h[1] - g[1] * rhs[j], d),
                    F(g[0] * rhs[j] - rhs[i] * h[0], d),
                )
                signs = [
                    rhs[a] - dot(r[2 * k : 2 * k + 2], v) for a, r in enumerate(level)
                ]
                assert min(signs) == 0 and signs.count(0) == 2
                new.append((*p, *v))
        vertices = new
    return vertices


def projected(n):
    rows = ziegler_rows(n, 3)
    vertices = product_vertices(n, rows)
    # Positive circuits of the eliminated two columns give an exact H-description.
    allrows = sum(rows, [])

    def circuits():
        for i, r in enumerate(allrows):
            if r[:2] == (0, 0):
                yield [i], [1]
        for i, j in combinations(range(3 * n), 2):
            v, w = allrows[i][:2], allrows[j][:2]
            if det(v, w) == 0 and dot(v, w) < 0:
                h = 0 if v[0] else 1
                yield [i, j], [abs(w[h]), abs(v[h])]
        for i, j, k in combinations(range(3 * n), 3):
            v, w, z = [allrows[s][:2] for s in (i, j, k)]
            t = (det(w, z), det(z, v), det(v, w))
            if min(t) > 0 or max(t) < 0:
                yield [i, j, k], list(map(abs, t))

    points = [v[2:] for v in vertices]
    assert len(set(points)) == n**3
    homogen = [ints((*p, F(1))) for p in points]
    planes = {
        ints(
            tuple(
                sum(m * allrows[i][j] for i, m in zip(ids, coeff)) for j in range(2, 7)
            )
        )
        for ids, coeff in circuits()
    }
    facets = []
    for h in planes:
        slack = [h[-1] * p[-1] - dot(h[:4], p[:4]) for p in homogen]
        assert min(slack) >= 0
        face = [i for i, s in enumerate(slack) if s == 0]
        if len(face) >= 4 and span_rank([homogen[i] for i in face]) == 4:
            facets.append((h, face))
    X = np.zeros((len(points), len(facets)), dtype=int)
    for j, (_, face) in enumerate(facets):
        X[face, j] = 1
    for i in range(len(points)):
        assert span_rank([facets[j][0][:4] for j in np.flatnonzero(X[i])]) == 4
    # The polygons' full graph survives. Count actual edges by intersecting all common facets.
    row_masks = [sum(1 << int(j) for j in np.flatnonzero(row)) for row in X]
    col_masks = [sum(1 << int(i) for i in np.flatnonzero(col)) for col in X.T]
    e = 0
    for i, j in combinations(range(len(X)), 2):
        mask = row_masks[i] & row_masks[j]
        if mask.bit_count() < 3:
            continue
        common = (1 << len(X)) - 1
        while mask:
            bit = mask & -mask
            common &= col_masks[bit.bit_length() - 1]
            mask -= bit
        e += common.bit_count() == 2
    assert e == 3 * n**3
    f2 = e + X.shape[1] - len(X)
    print(
        "projection",
        n,
        "f-vector",
        len(X),
        e,
        f2,
        X.shape[1],
        "fatness",
        F(e + f2, len(X) + X.shape[1]),
        flush=True,
    )
    density("projection" + str(n), X)


def determinant(matrix):
    a = [list(row) for row in matrix]
    sign, den = 1, 1
    for k in range(len(a) - 1):
        pivot = next((i for i in range(k, len(a)) if a[i][k]), None)
        if pivot is None:
            return 0
        if pivot != k:
            a[k], a[pivot] = a[pivot], a[k]
            sign = -sign
        for i in range(k + 1, len(a)):
            for j in range(k + 1, len(a)):
                value = a[i][j] * a[k][k] - a[i][k] * a[k][j]
                assert value % den == 0
                a[i][j] = value // den
        den = a[k][k]
    return sign * a[-1][-1]


def prism_certificate(n, r):
    from functools import lru_cache
    from math import isqrt

    d = 2 * r - 4
    levels = ziegler_rows(n, r)
    assert len(product_vertices(n, levels)) == n**r
    normals = [
        [ints(v[:d]) if any(v[:d]) else tuple(v[:d]) for v in level] for level in levels
    ]

    @lru_cache(maxsize=None)
    def positive(A):
        sign = 0
        for s in range(d + 1):
            x = (-1) ** s * determinant(A[:s] + A[s + 1 :])
            if not x or x * sign < 0:
                return False
            sign = 1 if x > 0 else -1
        return True

    degree = Counter()
    common = Counter()
    facets = 0
    for i, j in permutations(range(r), 2):
        for fixed in product(range(n), repeat=r - 2):
            row = list(fixed)
            for h in sorted((i, j)):
                row.insert(h, 0)
            for edge in range(n):
                row[j] = edge
                A = tuple(
                    sorted(
                        normals[h][p]
                        for h in range(r)
                        if h != i
                        for p in ((row[h],) if h == j else (row[h], (row[h] + 1) % n))
                    )
                )
                if not positive(A):
                    continue
                members = []
                for x, y in product(range(n), ((edge - 1) % n, edge)):
                    row[i], row[j] = x, y
                    v = sum(t * n**h for h, t in enumerate(row))
                    degree[v] += 1
                    members.append(v)
                common.update(combinations(sorted(members), 2))
                facets += 1
    assert (
        len(degree) == n**r
        and facets == r * n ** (r - 1)
        and set(degree.values()) == {2 * r}
    )
    e = sum(degree.values())
    fourth = sum(t * t for t in degree.values()) + 2 * sum(
        t * t for t in common.values()
    )
    lower = isqrt(10**6 * e**3 // (fourth * len(degree) * facets))
    print(
        "strict prism circuits",
        r,
        n,
        positive.cache_info().currsize,
        "V,F,incidences,delta",
        len(degree),
        facets,
        e,
        min(2 * r, 2 * n),
        "fourth moment, trace lower millesimals",
        fourth,
        lower,
    )


if __name__ == "__main__":
    regular24()
    h4()
    for n in (4, 6, 8):
        projected(n)
    prism_certificate(6, 5)
