"""Solve finite physical triangle packings and check both LP witnesses with integers."""

from collections import defaultdict
from fractions import Fraction as F
from math import lcm
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

WAVES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WAVES / "xsetseed_astra_w12_twosided"))
from graphs import physical_graph
from denominators import line


def solve(n, k, q, inv, stride):
    edges = physical_graph(n, k, q, inv, stride, 0x94D049BB133111EB % (1 << n))
    fwd, rev = [], []
    for rel in edges:
        f, r = defaultdict(set), defaultdict(set)
        for x, y in rel:
            f[x].add(y)
            r[y].add(x)
        fwd.append(f)
        rev.append(r)
    used = {}
    capacity = []
    incidence = []
    for a, b in sorted(edges[0]):
        for c in sorted(fwd[1][b] & rev[2][a]):
            for h, x, y in ((0, a, b), (1, b, c), (2, c, a)):
                key = (h, x, y)
                if key not in used:
                    used[key] = len(used)
                    capacity.append(min(len(rev[h - 1][x]), len(fwd[(h + 1) % 3][y])))
                incidence.append(used[key])
    t = len(incidence) // 3
    A = coo_matrix(
        (np.ones(3 * t, dtype=np.int64), (incidence, np.repeat(np.arange(t), 3)))
    ).tocsr()
    cap = np.array(capacity, dtype=np.int64)
    result = linprog(-np.ones(t), A_ub=A, b_ub=cap, bounds=(0, None), method="highs-ds")
    assert result.success

    def integral(vec):
        vals = [F(float(x)).limit_denominator(10000) for x in vec]
        den = lcm(*(v.denominator for v in vals))
        assert den < 10**8
        return np.array([int(v * den) for v in vals], dtype=np.int64), den

    pack, u = integral(result.x)
    cover, v = integral(-result.ineqlin.marginals)
    assert (
        pack.min() >= 0
        and cover.min() >= 0
        and np.all(A @ pack <= cap * u)
        and np.all(A.T @ cover >= v)
    )
    obj = F(int(pack.sum()), u)
    assert obj == F(int(cap @ cover), v)
    print("physical LP", n, k, q, inv, stride, t, obj, "denominators", u, v, flush=True)


if __name__ == "__main__":
    for n, k, q, prime, r1, r2 in [
        (10, 1, 3, 5, 1, 1),
        (12, 1, 4, 7, 1, 2),
        (14, 1, 5, 7, 1, 2),
    ]:
        _, _, inv, _, _ = line(n, prime, r1, r2)
        for stride in (0, 0x9E3779B97F4A7C15 % (1 << n)):
            solve(n, k, q, inv, stride)
