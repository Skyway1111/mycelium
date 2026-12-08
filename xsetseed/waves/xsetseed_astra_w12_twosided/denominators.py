"""Integer checks of simultaneous line hardness, center occupancy and bottom-tag smoothing."""

from fractions import Fraction
from math import gcd, isqrt, log2
from pathlib import Path
import json
import numpy as np

WAVES = Path(__file__).resolve().parent.parent


def line(n, prime, r1, r2):
    a, b = (30 * n + 32) // 64, (27 * n + 32) // 64
    radix = 1 << b
    inv = (r1 + radix * r2) * pow(prime, -1, radix**2) % (radix**2)
    p1 = (prime * (inv % radix) - r1) // radix
    p2 = (prime * inv - r1 - radix * r2) // radix**2
    assert prime * (inv % radix) == radix * p1 + r1
    assert prime * inv == radix**2 * p2 + r1 + radix * r2
    return a, b, inv, p1, p2


def occupancy(p1, p2, q, n_digits):
    if n_digits >= q and gcd(p1, q) == 1:
        return q
    return len(
        {(p1 * x + p2 * y) % q for x in range(n_digits) for y in range(n_digits)}
    )


def small():
    for n, prime in ((24, 31), (32, 127), (48, 1031), (64, 8191)):
        k = round(8.31925878247 * n / 64)
        g = 0
        for r1 in range(1, isqrt(prime) + 1, 2):
            for r2 in range(1, isqrt(prime) + 1):
                if gcd(r1, r2) != 1:
                    continue
                a, b, inv, p1, p2 = line(n, prime, r1, r2)
                seen = occupancy(p1, p2, prime, 1 << k)
                if 2 * seen >= prime:
                    g = 1
                    break
            if g:
                break
        assert g
        B = 1 << b
        H = 1 << (b - k)
        V = 1 << (2 * b - a)
        pts = np.sort((np.arange(H, dtype=np.int64) * (inv % B)) % B)
        ext = np.r_[pts, pts + B]
        # Discrete interval counts change when a site enters or leaves.
        starts = np.unique(np.r_[(pts + 1) % B, (pts - V + 1) % B, 0])
        cnt = np.searchsorted(ext, starts + V) - np.searchsorted(ext, starts)
        lo, hi = int(cnt.min()), int(cnt.max())
        assert 0 < lo <= Fraction(H * V, B) <= hi
        print("middle intervals", n, prime, k, seen, lo, Fraction(H * V, B), hi)


def hard():
    path = WAVES / "xsetseed_astra_w5_omegak" / "finite_lines.jsonl"
    for row in map(json.loads, path.read_text().splitlines()):
        n, D = row["n"], row["Q"]
        if n < 160:
            continue
        a, b, inv, p1, p2 = line(n, D, row["r1"], row["r2"])
        assert (inv, p1, p2) == (row["I"], row["p1"], row["p2"])
        assert all(D % i for i in range(2, isqrt(D) + 1))
        residues = np.arange(1, D, dtype=np.int64)
        plus = residues * ((p1 + p2) % D) % D
        minus = residues * ((p1 - p2) % D) % D
        total = np.zeros_like(residues)
        for _ in range(row["k"]):
            total += np.minimum(
                np.minimum(plus, D - plus), np.minimum(minus, D - minus)
            )
            plus, minus = 2 * plus % D, 2 * minus % D
        assert (
            2 * int(total.min()) >= D and int(total.min()) == row["min_width_numerator"]
        )
        k = round(8.31925878247 * n / 64)
        B = 1 << b
        V = 1 << (2 * b - a)
        H = 1 << (b - k)
        N = 1 << k
        W = 2 * ((1 << (n - a)) - 1)
        mod = 1 << (n - k)
        assert occupancy(p1, p2, D, N) == D
        assert H >= 2 * D and V >= 8 * row["r1"] and D * V >= 8 * B
        error = Fraction(mod * N * ((row["r1"] + row["r2"]) * B + row["r1"]), B**2 * D)
        assert error < W / 4 and D * W < mod / 2
        print("hard line and smoothing", n, D, k, int(total.min()), "all slopes", D - 1)
    k = 8.319258782471929
    gamma = log2(3.295845387444707) - 1
    peak = 2 * k - 15
    last = 10 - k
    print(
        "peak and last",
        peak,
        last,
        64 - k + gamma * peak,
        64 - k + gamma * last + peak - last,
    )


if __name__ == "__main__":
    small()
    hard()
