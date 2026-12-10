"""Fit oriented two-step mass bounds for an existing physical kernel."""
import argparse
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from heal import HERE, relation, digit, integer_kernel, square, certifies, search, shared_upper
from skew_profile import profile


def orient(q, k, p, steps):
    n = len(p)
    diag = np.diag(q)
    work = (q + p[:, None] - p).astype(np.float32)
    np.fill_diagonal(work, -1e22)
    left, right = np.triu_indices(n, 1)
    best = np.inf
    step = np.mean(diag) / k * 1.4
    for it in range(steps):
        picks = np.argpartition(work, n - k + 1, axis=1)[:, n - k + 1:]
        rows = diag + np.take_along_axis(work, picks, axis=1).sum(1)
        chosen = np.argpartition(rows, n - k)[n - k:]
        value = rows[chosen].sum()
        if value < best and (it % 12 == 0 or it == steps - 1):
            best = value
            residual = (work[left, right] - work[right, left]) * .5 - (p[left] - p[right])
            quantum = max(1, (int(np.abs(residual).max()) + 32765) // 32766)
            packed = np.rint(residual / quantum).astype(np.int16)
        # Each directed row contribution has the opposite derivative in its reverse.
        ix, jx = chosen[:, None], picks[chosen]
        move = step * (.18 ** (it / steps))
        work[ix, jx] -= move
        work[jx, ix] += move
    return p, packed, quantum


def discover(s, t, L, steps, rounds):
    n, d = 1 << L, 65536
    physical = relation(L, digit(s, L), digit(t, L))
    K = np.zeros(physical.shape)
    with np.load(HERE/'tmp'/f'law-{L}-{s}-{t}.npz') as f:
        K[np.where(physical)] = f['w']
    U = integer_kernel(K, physical)
    q = square(U)
    v = eigsh(csr_matrix(U/d), k=3, which='LM', return_eigenvectors=False,
              v0=np.random.default_rng(23).normal(size=n))
    raw = max(abs(x) for x in v if abs(x) < .99)
    cap = next(c for delta in (.0015, .0025, .004, .007)
               if certifies(U, c := int((raw + delta) * 100000) + 1) is not None)
    z = np.arange(1, n+1)/n
    base = z[:, None]*z
    lim = base**.625
    sorted_rows = np.cumsum(np.sort(U, axis=1)[:, ::-1], axis=1)
    row = np.sort(sorted_rows, axis=0)[::-1].cumsum(0)/(n*d)
    radial = base + (cap/100000)*np.sqrt(base*(1-z[:, None])*(1-z))
    fixed = np.minimum(np.minimum(row, row.T), radial)
    cov = shared_upper(q, np.zeros(n, dtype=np.int64))
    potentials = []
    witnesses = []
    for k in [round(n*.07), round(n*.1)]:
        _, p = search(q, k, 85)
        potentials.append(p)
        cov = np.minimum(cov, shared_upper(q, p))
    for it in range(rounds + 1):
        variance = np.maximum(0, cov/(n*d*d) - z*z)
        variance[:-1] = np.minimum(variance[:-1], variance[-2::-1])
        mu = base + np.sqrt(variance[:, None]*z*(1-z))
        error = np.minimum(fixed, np.minimum(mu, mu.T)) - lim
        i, j = np.unravel_index(error.argmax(), error.shape)
        print(s, t, L, it, cap, int(np.sum(error > 1e-10)),
              (int(i+1), int(j+1)), round(float(error.max()), 8), flush=True)
        if error.max() < 1e-10:
            path = HERE/f'dual-{L}-{s}-{t}.npz'
            np.savez_compressed(path, U=U.astype(np.uint16), rho=cap,
                                penalties=np.asarray(potentials), skew_p=np.array([v[0] for v in witnesses]),
                                skew_tris=np.array([v[1] for v in witnesses]),
                                skew_q=np.asarray([v[2] for v in witnesses], dtype=np.int64))
            return
        if it == rounds:
            return
        k = int(i + 1)
        assert 1 < k < n
        _, p = search(q, k, 85)
        witness = orient(q, k, p, steps)
        cov = np.minimum(cov, profile(q, *witness))
        witnesses.append(witness)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('s')
    parser.add_argument('t')
    parser.add_argument('width', type=int)
    parser.add_argument('--steps', type=int, default=380)
    parser.add_argument('--rounds', type=int, default=5)
    a = parser.parse_args()
    discover(a.s, a.t, a.width, a.steps, a.rounds)
