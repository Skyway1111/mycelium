"""Exact graph cores, supporting slacks and finite-design Gram certificates."""

from itertools import combinations, product
from math import gcd, lcm
import numpy as np


def rank(a):
    rows = [list(map(int, row)) for row in a]
    k = 0
    for col in range(a.shape[1]):
        p = next((i for i in range(k, len(rows)) if rows[i][col]), None)
        if p is None:
            continue
        rows[p], rows[k] = rows[k], rows[p]
        pivot = rows[k]
        for i in range(k + 1, len(rows)):
            t = rows[i][col]
            if t:
                row = [a * pivot[col] - b * t for a, b in zip(rows[i], pivot)]
                g = gcd(*row)
                rows[i] = [a // g for a in row] if g else row
        k += 1
    return k


def degeneracy(graph):
    import heapq

    n, m = graph.shape
    neighbors = [list(n + np.flatnonzero(row)) for row in graph] + [
        list(np.flatnonzero(col)) for col in graph.T
    ]
    deg = list(map(len, neighbors))
    heap = [(d, i) for i, d in enumerate(deg)]
    heapq.heapify(heap)
    out = 0
    while heap:
        d, i = heapq.heappop(heap)
        if deg[i] != d:
            continue
        out = max(out, d)
        deg[i] = -1
        for j in neighbors[i]:
            if deg[j] > 0:
                deg[j] -= 1
                heapq.heappush(heap, (deg[j], j))
    return out


def e_simplex():
    # Scale the primal vertices by 2 to keep every coordinate integral.
    primal = 5 * np.eye(5, dtype=int) - 1
    pts = np.vstack((2 * primal, -3 * primal))
    pairs = list(combinations(range(5), 2))
    slack = np.array([6 - pts[:, i] - pts[:, j] for i, j in pairs]).T
    assert slack.min() == 0 and np.all(pts.sum(axis=1) == 0)
    inc = slack == 0
    for l, (i, j) in enumerate(pairs):
        assert set(np.flatnonzero(inc[:, l])) == {i, j} | {
            k + 5 for k in range(5) if k not in (i, j)
        }
    X = np.column_stack((np.ones(len(pts), dtype=int), pts))
    assert rank(X) == 5 and all(
        rank(X[slack[:, j] == 0]) == 4 for j in range(slack.shape[1])
    )
    assert degeneracy(inc) == 4
    return slack.size


def lifted_grid(m):
    pts = np.array(list(product(range(m + 1), repeat=3)))
    z = (pts * pts).sum(axis=1)
    cols = []
    for cell in product(range(m), repeat=3):
        cell = np.array(cell)
        diff = pts - cell
        slack = (diff * (diff - 1)).sum(axis=1)
        assert slack.min() == 0 and (slack == 0).sum() == 8
        cols.append(slack)
    for j in range(3):
        cols.extend([pts[:, j], m - pts[:, j]])
    cols.append(m * pts.sum(axis=1) - z)
    sl = np.array(cols).T
    assert sl.min() == 0 and (sl[:, -1] == 0).sum() == 8
    X = np.column_stack((np.ones(len(pts), dtype=int), pts, z))
    assert rank(X) == 5 and all(rank(X[sl[:, j] == 0]) == 4 for j in range(sl.shape[1]))
    core = degeneracy(sl == 0)
    assert core == 5
    return sl.shape, core, sl.size


def nonuniform_grid():
    axes = ((-3, 1, 6), (0, 1, 4, 9), (-2, -1, 1, 2, 5))
    points = np.array(list(product(*axes)), dtype=np.int64)

    def value(i, x):
        return x**2 + i * x**4

    z = sum(value(i, points[:, i]) for i in range(3))

    def chord_slack(edges):
        scale = lcm(*(b - a for a, b in edges))
        out = scale * z
        for i, (a, b) in enumerate(edges):
            out -= scale * value(i, a) + scale // (b - a) * (
                value(i, b) - value(i, a)
            ) * (points[:, i] - a)
        return out

    slacks = []
    for edges in product(*(list(zip(axis, axis[1:])) for axis in axes)):
        s = chord_slack(edges)
        box = np.logical_and.reduce(
            [np.isin(points[:, i], e) for i, e in enumerate(edges)]
        )
        assert np.array_equal(s == 0, box)
        slacks.append(s)
    for i, axis in enumerate(axes):
        slacks.extend((points[:, i] - axis[0], axis[-1] - points[:, i]))
    slacks.append(-chord_slack([(a[0], a[-1]) for a in axes]))
    sl = np.array(slacks).T
    X = np.column_stack((np.ones(len(points), dtype=int), points, z))
    assert sl.min() == 0 and rank(X) == 5
    assert all(rank(X[sl[:, j] == 0]) == 4 for j in range(sl.shape[1]))
    assert degeneracy(sl == 0) == 5
    return sl.shape, sl.size


def reps(q):
    return (
        [(1, x, y) for x in range(q) for y in range(q)]
        + [(0, 1, y) for y in range(q)]
        + [(0, 0, 1)]
    )


def plane(q):
    pts = np.asarray(reps(q), dtype=np.int64)
    I = (pts @ pts.T % q == 0).astype(np.int64)
    assert np.all(I @ I.T == np.eye(len(pts), dtype=np.int64) * q + 1)
    assert (q + 1) ** 2 > 25 * q
    return I.shape, I.sum()


def unital(q):
    nr = next(a for a in range(2, q) if all(x * x % q != a for x in range(q)))
    Q = q * q

    def mult(a, b):
        return (a % q * (b % q) + nr * (a // q) * (b // q)) % q + q * (
            (a % q * (b // q) + (a // q) * (b % q)) % q
        )

    table = np.array([[mult(a, b) for b in range(Q)] for a in range(Q)])
    norm = np.array([((a % q) ** 2 - nr * (a // q) ** 2) % q for a in range(Q)])
    lines = np.asarray(reps(Q))
    pts = lines[norm[lines].sum(axis=1) % q == 0]
    val = table[pts[:, None, :], lines[None, :, :]]
    inc = ((val % q).sum(axis=2) % q == 0) & ((val // q).sum(axis=2) % q == 0)
    inc = inc[:, inc.sum(axis=0) > 1].astype(np.int64)
    v = len(pts)
    assert (
        v == q**3 + 1
        and np.all(inc.sum(axis=0) == q + 1)
        and np.all(inc.sum(axis=1) == q * q)
    )
    assert np.all(inc @ inc.T == (q * q - 1) * np.eye(v, dtype=np.int64) + 1)
    return inc.shape, int(inc.sum())


if __name__ == "__main__":
    print("E1 simplex slacks, core:", e_simplex(), 4)
    for m in (2, 3, 4, 6):
        print("grid", m, lifted_grid(m))
    print("nonuniform separable grid:", nonuniform_grid())
    print("projective plane:", plane(23))
    for q in (3, 5, 7):
        print("Hermitian unital", q, unital(q))
    assert 25**2 > 25 * (25 - 1) and 23**2 < 25 * (23 - 1)
