"""Upper-bound same-set two-step mass by redistributing weight between orientations."""
import numpy as np


def profile(square, potential, triangle, quantum):
    n = len(square)
    assert square.dtype == np.int64 and np.array_equal(square, square.T)
    assert potential.shape == (n,) and potential.dtype.kind == 'i'
    assert triangle.shape == (n * (n - 1) // 2,) and triangle.dtype == np.int16
    assert 0 < quantum <= 1 << 32
    entry_bound = int(np.abs(square).max()) + 2 * max(map(abs, map(int, potential))) + 32768 * quantum
    assert n * n * entry_bound < 1 << 62
    left, right = np.triu_indices(n, 1)
    oriented = square + potential[:, None].astype(np.int64) - potential
    correction = triangle.astype(np.int64) * quantum
    oriented[left, right] += correction
    oriented[right, left] -= correction
    np.fill_diagonal(oriented, -(1 << 62))
    desc = np.sort(oriented, axis=1)[:, :0:-1]
    diagonal = np.diag(square)
    stars = np.column_stack((diagonal, diagonal[:, None] + np.cumsum(desc, axis=1)))
    return np.diag(np.cumsum(np.sort(stars, axis=0)[::-1], axis=0)).copy()


def self_check():
    from itertools import combinations
    rng = np.random.default_rng(234115)
    for n in range(2, 11):
        for _ in range(8):
            a = rng.integers(0, 18, (n, n), dtype=np.int64)
            q = a @ a.T
            p = rng.integers(-11, 12, n)
            skew = rng.integers(-7, 8, n * (n - 1) // 2, dtype=np.int16)
            ub = profile(q, p, skew, 3)
            for k in range(1, n + 1):
                exact = max(int(q[np.ix_(s, s)].sum()) for s in combinations(range(n), k))
                assert exact <= ub[k-1]
                if k in (1, n):
                    assert exact == ub[k-1]
    print('72 orientations checked against exhaustive subset masses')


if __name__ == '__main__':
    self_check()
