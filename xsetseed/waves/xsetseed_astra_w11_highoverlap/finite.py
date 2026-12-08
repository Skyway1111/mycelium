"""Integer certificates for four-sparse exact carry on one parity component."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "xsetseed_astra_w10_frontier"))
from sparse_four import carry, smallest_indices, walsh


def caps(r, ray, group, whole):
    allowed, spectrum = carry(r)
    n = len(allowed)
    degree = int(allowed.sum())
    correlations = walsh(spectrum * spectrum) // n
    totals = np.cumsum(np.sort(correlations)[::-1], dtype=np.int64)
    indices = np.arange(n)
    checked = []
    for t, b, edits in (
        (ray, ray, 8),
        (group, group - ray + 1, 16),
        (whole, whole - group + 1, 64),
    ):
        total = int(totals[t - 1])
        assert (t * degree - 4 * n) * b > t * total, (r, t, b, "single extras")
        remaining = np.flatnonzero(2 * (degree - correlations) * (b - edits) <= 2 * total)
        checks = 0
        for d in remaining:
            if not d:
                continue
            # Reversal of all suffix bits preserves the carry language.
            reflected = int(f"{d:0{r - 1}b}"[::-1], 2)
            if reflected < d:
                continue
            difference = allowed ^ allowed[indices ^ d]
            occupancies = walsh(walsh(difference.astype(np.int64)) * spectrum) // n
            bound = int(np.partition(occupancies, n - t)[-t:].sum())
            assert int(difference.sum()) * (b - edits) > bound, (r, t, int(d), b, bound)
            checks += 1
        checked.append(checks)
    return whole - 1, checked


def dual(r, leaks, steps, scale=4096):
    # Floating point only proposes a candidate. Every reported inequality is integer.
    allowed, spectrum = carry(r)
    n = len(allowed)
    bad = np.flatnonzero(~allowed)
    z = np.clip(spectrum / 16, -1, 1)
    moment = np.zeros(n)
    square = np.ones(n)
    best = (0, 0)
    for iteration in range(steps + 1):
        cert = np.rint(scale * z).astype(np.int64)
        assert int(np.abs(cert).max()) <= scale
        h = walsh(cert)
        costs = h[bad]
        four = bad[smallest_indices(costs, 4)]
        rest = bad[smallest_indices(costs, 4 + leaks)]
        value = int(
            h[allowed].sum()
            - 9 * np.maximum(-h[allowed], 0).sum()
            - 3 * (np.maximum(-h[four], 0).sum() + np.maximum(-h[rest], 0).sum())
        )
        if value > best[0]:
            best = (value, iteration)
        gradient = allowed.astype(np.int32)
        gradient[allowed & (h < 0)] += 9
        gradient[four[h[four] < 0]] += 3
        gradient[rest[h[rest] < 0]] += 3
        gradient = walsh(gradient).astype(float)
        moment = 0.85 * moment + 0.15 * gradient
        square = 0.98 * square + 0.02 * (gradient * gradient)
        z = np.clip(z + (0.08 / (1 + iteration / 160)) * moment / np.sqrt(square + 1e-12), -1, 1)
    return best, 10 * n * scale


if __name__ == "__main__":
    for r, ray, plane, whole, trial, steps in (
        (14, 0, 0, 0, 5, 220),
        (15, 0, 0, 0, 35, 220),
        (16, 136, 312, 625, 170, 330),
        (17, 165, 370, 690, None, 340),
        (18, 200, 440, 800, None, 80),
        (19, 243, 526, 905, None, 40),
    ):
        count, checked = caps(r, ray, plane, whole) if whole else (None, [])
        leaks = trial if trial is not None else count
        (value, it), limit = dual(r, leaks, steps)
        assert value > limit, (r, value, limit)
        print(r, ray, plane, whole, count, checked, leaks, it, value, limit, flush=True)
