"""Anchored maximum-defect rectangle certificates for unrestricted width-nine carry."""

from collections import Counter
from pathlib import Path
import importlib.util
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

S = np.array([v for v in range(256) if not v & (v >> 1)])
ok = np.zeros(256, bool)
ok[S] = True
w = np.array(
    [
        10,
        10,
        7,
        10,
        10,
        7,
        7,
        16,
        7,
        7,
        50,
        13,
        13,
        10,
        10,
        7,
        10,
        10,
        13,
        13,
        10,
        7,
        7,
        56,
        7,
        7,
        50,
        50,
        7,
        16,
        16,
        7,
        10,
        10,
        10,
        10,
        7,
        10,
        10,
        7,
        7,
        16,
        7,
        7,
        50,
        13,
        13,
        10,
        10,
        7,
        10,
        10,
        13,
        13,
        10,
    ]
)
den = 160
lookup = np.zeros(256, dtype=np.int64)
lookup[S] = w


def check(pen):
    D = (2 * int(w.sum()) - den - 1) // pen
    stats = Counter()
    failures = []
    for deg in range(1, D + 1):
        for delta in np.flatnonzero(~ok):
            cc = ok[delta ^ S[:, None] ^ S]
            tg = (den + pen * deg, den + pen)

            def search(A, B, aa, bb):
                stats["nodes"] += 1
                while True:

                    def refine(P, Q, other, target):
                        # Each candidate needs degree at most deg against already required opposite vertices.
                        used = (~cc[:, other]).sum(axis=1)
                        allow = deg - used
                        fixed = (~cc[:, other]) @ w[other]
                        free = Q & ~other
                        sort = np.sort((~cc[:, free]) * w[free], axis=1)[:, ::-1]
                        sums = np.column_stack(
                            (np.zeros(len(w), dtype=int), np.cumsum(sort, axis=1))
                        )
                        val = (
                            cc[:, Q] @ w[Q]
                            + fixed
                            + sums[np.arange(len(w)), np.clip(allow, 0, sort.shape[1])]
                        )
                        return P & (allow >= 0) & (2 * val > target)

                    a = refine(A, B, bb, tg[1])
                    b = refine(B, A, aa, tg[0])
                    stats["passes"] += 1
                    if (
                        np.any(aa & ~a)
                        or np.any(bb & ~b)
                        or 2 * w[a].sum() <= tg[0]
                        or 2 * w[b].sum() <= tg[1]
                    ):
                        return True
                    if np.array_equal(a, A) and np.array_equal(b, B):
                        break
                    A, B = a, b
                if deg == 1:
                    # Full rectangle consists of the false anchors and their true neighbours.
                    left = np.r_[delta ^ S[B], 0]
                    right = np.r_[S[A], delta]
                    n, m = len(left), len(right)
                    v = 2 * lookup[left[:, None] ^ right]
                    L = n + m + 2
                    cap = np.zeros((L, L), dtype=np.int64)
                    cap[-2, :n] = v.sum(axis=1)
                    cap[:n, n : n + m] = v
                    cap[: n + m, -1] = den
                    upper = int(
                        v.sum() - maximum_flow(csr_matrix(cap), L - 2, L - 1).flow_value
                    )
                    stats["flow"] += 1
                    if upper <= pen:
                        return True
                # A branch fixes one membership, and both decisions are exhaustive.
                scores = [
                    np.where(P & ~F, (~cc[:, Q]) @ w[Q], -1)
                    for P, F, Q in ((A, aa, B), (B, bb, A))
                ]
                side = int(scores[1].max() > scores[0].max())
                i = int(np.argmax(scores[side]))
                if scores[side][i] < 0:
                    return False
                p = (B if side else A).copy()
                p[i] = False
                f = (bb if side else aa).copy()
                f[i] = True
                if side:
                    return search(A, p, aa, bb) and search(A, B, aa, f)
                return search(p, B, aa, bb) and search(A, B, f, bb)

            full = np.ones(len(w), bool)
            empty = ~full
            if not search(full, full, empty, empty):
                failures.append((deg, int(delta)))
    return failures, stats


if __name__ == "__main__":
    module = (
        Path(__file__).resolve().parents[1]
        / "xsetseed_astra_w14_stridecarry"
        / "rectangles.py"
    )
    sp = importlib.util.spec_from_file_location("previous_rectangles", module)
    rect = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(rect)
    labels, orbits, n = rect.family(8)
    assert (
        list(S) == labels
        and w.sum() * 16 == den * 75
        and all(rect.violation(ids, w, den) is None for ids in orbits)
    )
    failures, counts = check(192)
    assert not failures
    print(
        "pure closures/orbits, false differences, branch counts:",
        n,
        len(orbits),
        201,
        counts,
    )
