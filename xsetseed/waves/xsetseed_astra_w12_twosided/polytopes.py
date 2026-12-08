"""Exact facet, Gram and four-cycle certificates; numerical normalized nuclear norms."""

from itertools import combinations, product
from fractions import Fraction
from math import sqrt
from random import Random
import numpy as np


def minor4(a):
    # Cofactor expansion in fixed dimension, all entries are Python integers.
    if len(a) == 1:
        return a[0][0]
    return sum(
        (-1) ** i * x * minor4([row[:i] + row[i + 1 :] for row in a[1:]])
        for i, x in enumerate(a[0])
    )


def supporting(points):
    facets = set()
    for chosen in combinations(range(len(points)), 4):
        b = [points[i] for i in chosen]
        delta = [[p[j] - b[0][j] for j in range(4)] for p in b[1:]]
        normal = [
            (-1) ** i * minor4([v[:i] + v[i + 1 :] for v in delta]) for i in range(4)
        ]
        if not any(normal):
            continue
        vals = [sum(x * (y - z) for x, y, z in zip(normal, p, b[0])) for p in points]
        if min(vals) == max(vals):
            continue
        if min(vals) >= 0 or max(vals) <= 0:
            facets.add(tuple(i for i, x in enumerate(vals) if x == 0))
    return sorted(facets)


def calc(v, facets):
    mat = np.zeros((v, len(facets)), dtype=np.int64)
    for i, face in enumerate(facets):
        mat[list(face), i] = 1
    return mat


def verify_moments(mat):
    r, c = mat.sum(axis=1), mat.sum(axis=0)
    gr = mat @ mat.T
    tracesq = int((gr * gr).sum())
    four = (tracesq - int(r @ r + c @ c - r.sum())) // 4
    assert 4 * four == tracesq - int(r @ r + c @ c - r.sum())
    assert 4 * four <= r @ (r - 1) + 2 * (c @ (c - 1))
    assert 4 * four <= c @ (c - 1) + 2 * (r @ (r - 1))
    assert tracesq <= 2 * (r @ r) + 3 * (c @ c)
    return four


def cyclic(v):
    e = [{i, (i + 1) % v} for i in range(v)]
    facets = {tuple(sorted(x | y)) for x, y in combinations(e, 2) if x.isdisjoint(y)}
    assert len(facets) == v * (v - 3) // 2
    if v <= 12:
        assert facets == set(supporting([[i, i**2, i**3, i**4] for i in range(v)]))
    A = calc(v, sorted(facets))
    gram = A @ A.T
    for i, j in product(range(v), repeat=2):
        d = min((i - j) % v, (j - i) % v)
        assert gram[i, j] == (
            2 * v - 6 if d == 0 else v - 2 if d == 1 else 3 if d == 2 else 4
        )
    theta = 2 * np.pi * np.arange(v) / v
    edge_fourier = np.abs(1 + np.exp(1j * theta))
    coeff = np.fft.ifft(edge_fourier).real
    upper = sqrt(2 * coeff[0] * (coeff[0] + max(coeff[2 : v - 1])))
    cosines = np.cos(theta[:, None] * np.arange(2, v - 1))
    cos3 = np.cos(3 * theta)
    mixture = 0.1 * cos3 + 0.9 * cosines.mean(axis=1)
    lower = np.mean(edge_fourier * np.sqrt(np.maximum(0, 2 + 2 * mixture)))
    scale = 1 + cos3 / 28
    row = np.mean(edge_fourier * scale)
    columns = 2 * np.mean((edge_fourier / scale)[:, None] * (1 + cosines), axis=0)
    upper = min(upper, sqrt(row * max(columns)))
    spectral = np.sqrt(np.maximum(0, np.linalg.eigvalsh(gram))).sum() / sqrt(A.size)
    assert max(lower, spectral) <= upper + 1e-8
    print("cyclic Fourier interval", v, f"{max(lower, spectral):.9f}", f"{upper:.9f}")
    return A


def product_poly(v, w):
    verts = list(product(range(v), range(w)))
    f = [
        tuple(i for i, (x, y) in enumerate(verts) if x in {k, (k + 1) % v})
        for k in range(v)
    ]
    f += [
        tuple(i for i, (x, y) in enumerate(verts) if y in {k, (k + 1) % w})
        for k in range(w)
    ]
    assert all(sum(i in face for face in f) == 4 for i in range(v * w))
    return calc(v * w, f)


def cubic(q):
    pts = list(product(range(q + 1), repeat=3))
    # Sum of (x-a)(x-a-1) is integral and nonnegative on the entire lattice.
    faces = [
        tuple(
            i
            for i, p in enumerate(pts)
            if sum((x - y) * (x - y - 1) for x, y in zip(p, a)) == 0
        )
        for a in product(range(q), repeat=3)
    ]
    faces.append(tuple(i for i, p in enumerate(pts) if all(x in (0, q) for x in p)))
    faces.extend(
        tuple(i for i, p in enumerate(pts) if p[j] == a)
        for j in range(3)
        for a in (0, q)
    )
    if q == 2:
        assert set(faces) == set(
            supporting([list(p) + [sum(x * x for x in p)] for p in pts])
        )
    assert all(len(f) == 8 for f in faces[: q**3 + 1])
    return calc(len(pts), faces)


def sphere(seed, n=12):
    rng = Random(seed)
    pts = []
    while len(pts) < n:
        x = [rng.randrange(-25, 26) for _ in range(3)]
        if x not in pts:
            pts.append(x)
    # Homogeneous rational inverse stereographic points, affine charts have positive denominator.
    h = []
    for x in pts:
        t = sum(z * z for z in x)
        h.append([2 * z for z in x] + [t - 1, t + 1])
        assert sum(z * z for z in h[-1][:4]) == h[-1][4] ** 2
    facets = []
    for ix in combinations(range(n), 4):
        mat = [h[j] for j in ix]
        normal = [
            (-1) ** i * minor4([v[:i] + v[i + 1 :] for v in mat]) for i in range(5)
        ]
        signs = [sum(x * y for x, y in zip(p, normal)) for p in h]
        assert signs.count(0) == 4, "sample is not in general position"
        if min(signs) >= 0 or max(signs) <= 0:
            facets.append(ix)
    return calc(n, facets)


if __name__ == "__main__":
    def coefficient(l):
        return Fraction((-1)**(abs(l) + 1), 4 * l*l - 1)

    b = Fraction(1, 28)
    def column_bound(l):
        cross = (coefficient(l - 3) + coefficient(l + 3)) / 2
        return (1 + coefficient(l)) * (1 + b*b/(1-b)) - b * (coefficient(3) + cross)

    assert column_bound(3) == Fraction(21256, 21021)
    assert column_bound(5) == Fraction(11263048, 11133045)
    assert (1 + coefficient(7)) * (1 + b*b/(1-b)) < column_bound(3) < column_bound(5)
    rng = Random(317)
    cases = 0
    for typ, mat in (
        [("cyclic " + str(v), cyclic(v)) for v in (6, 8, 12, 32, 64, 128)]
        + [
            ("polygons", product_poly(7, 11)),
            ("lift 2", cubic(2)),
            ("lift 4", cubic(4)),
        ]
        + [("sphere " + str(seed), sphere(seed)) for seed in (3, 23, 37)]
    ):
        four = verify_moments(mat)
        for _ in range(100):
            rows = rng.sample(range(mat.shape[0]), rng.randrange(1, mat.shape[0] + 1))
            cols = rng.sample(range(mat.shape[1]), rng.randrange(1, mat.shape[1] + 1))
            verify_moments(mat[np.ix_(rows, cols)])
            cases += 1
        spec = np.linalg.eigvalsh((mat @ mat.T).astype(float))
        lower = sum(np.sqrt(np.maximum(spec, 0))) / sqrt(mat.size)
        print(typ, mat.shape, int(mat.sum()), four, f"{lower:.8f}")
    print("restricted fourth-moment checks", cases)
