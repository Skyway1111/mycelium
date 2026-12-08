"""Carry-transfer counts, two-window physical checks and original-cut triangle LPs."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import log2
from pathlib import Path
from random import Random
import sys

WAVES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WAVES / "xsetseed_astra_w4_ylang"))
from carry_bound import T


@cache
def transitions(s, g, h, d):
    a, b, c, e, f = s
    out = []
    for x, w in product(range(2), repeat=2):
        i = x + d + a
        j = (x ^ w) + g + b
        k = ((i % 2) ^ w) + g + c
        l = w + h + e
        z = ((k ^ l) & 1) - ((j ^ l) & 1) - f
        out.append(((i // 2, j // 2, k // 2, l // 2, int(z < 0)), z % 2))
    return out


@cache
def pair_transition(s, t, g, h):
    res = Counter()
    for d in range(2):
        for a, v in transitions(s, g, h, d):
            for b, w in transitions(t, g, h, d):
                if v == w:
                    res[tuple(sorted((a, b)))] += 1
    return res


def blocks(sizes):
    maxima = Counter()
    for g, h, c, e in product(range(2), repeat=4):
        st = (0, c, c, e, 0)
        seen = {(st, st): 1}
        for k in range(max(sizes)):
            nxt = Counter()
            for (s, t), v in seen.items():
                for z, w in pair_transition(s, t, g ^ (k % 2), h ^ (k % 2)).items():
                    nxt[z] += v * w
            seen = nxt
            if k + 1 in sizes:
                maxima[k + 1] = max(maxima[k + 1], sum(seen.values()))
    assert maxima[8] == 82670665728
    return maxima


def root_interval(coeff, a, b):
    lo, hi = F(a), F(b)

    def at(x):
        y = 0
        for c in coeff[::-1]:
            y = y * x + c
        return y

    assert at(lo) < 0 < at(hi)
    for i in range(55):
        mid = (lo + hi) / 2
        if at(mid) > 0:
            hi = mid
        else:
            lo = mid
    return lo, hi


def bisect_poly(coeff, a, b):
    lo, hi = root_interval(coeff, a, b)
    return float((lo + hi) / 2)


@cache
def binary_log(value):
    x = F(value)
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    x /= F(2) ** exponent
    if x < 1:
        x *= 2
        exponent -= 1
    assert 1 <= x < 2

    def ln(y):
        v = (y - 1) / (y + 1)
        low = 2 * sum(v ** (2 * i + 1) / (2 * i + 1) for i in range(18))
        return low, low + 2 * v**37 / (37 * (1 - v * v))

    scale = 1 << 50
    pos = int(x * scale)
    bot, top = ln(F(2))
    return exponent + ln(F(pos, scale))[0] / top, exponent + ln(F(pos + 1, scale))[
        1
    ] / bot


def exponent_certificates(pair_count, bottom_count):
    def root_log(coeff, a, b):
        lo, hi = root_interval(coeff, a, b)
        return binary_log(lo)[0], binary_log(hi)[1]

    lam = root_log([-4, -2, 0, -3, 1], 3, 4)
    mu = root_log([-4, 13, -11, 1], 9, 10)
    expected = (57770862, 57594167, 52856681, 55354904, 58631939, 58957776)
    for l, m, a, b in product(
        lam, mu, binary_log(pair_count), binary_log(bottom_count)
    ):
        gamma, ge, eta, theta = l - 1, m / 2 - 1, 5 - a / 64, 3 - b / 64
        k = (64 - 8 * gamma) / 7
        q = 34 - k - 4 * gamma
        H = eta * (k - 3) + theta * (10 - k)
        values = (
            64 - k + eta * (4 * k - 30),
            64 - k + 3 * eta,
            34 + 4 * k - q + 2 * H,
            64 - k + 4 * (ge - gamma),
            34 + 3 * k + 4 * (ge - gamma),
            34 + 3 * k,
        )
        assert all(j < num * 10**6 < j + 1 for j, num in zip(expected, values))
    # w H_2(v/w) increases with w for fixed v.
    k_low = (64 - 8 * (lam[1] - 1)) / 7
    w = 34 - k_low - 4 * (lam[0] - 1) - 13
    v = F(1253, 50000)
    loss = v + v * binary_log(w / v)[1] + (w - v) * binary_log(w / (w - v))[1]
    assert loss < 4 * k_low - 33
    return expected


def alternating_rate():
    def step(v, M):
        return tuple(sum(v[j] for j in row) for row in M)

    for a, b in ((0, 3), (3, 0), (1, 2), (2, 1)):

        def advance(x):
            return step(step(x, T[b]), T[a])

        chain = [(0,) + (1,) * 15]
        for i in range(24):
            chain.append(advance(chain[-1]))
        assert all(
            advance(chain[3])[i]
            == 11 * chain[3][i] - 13 * chain[2][i] + 4 * chain[1][i]
            for i in range(16)
        )
        bounds = [F(y, x) for x, y in zip(*chain[-2:]) if x]
        assert min(bounds) > 9 and max(bounds) < 10
    return bisect_poly([-4, 13, -11, 1], 9, 10)


def bottom_block(bits):
    best = 0
    for g, h, c, e in product(range(2), repeat=4):
        states = {(c, e, c, e): 1}
        for i in range(bits):
            nxt = Counter()
            G = g ^ (i % 2)
            H = h ^ (i % 2)
            for (l, r, L, R), v in states.items():
                if l ^ r ^ L ^ R:
                    continue
                for x, w, W in product(range(2), repeat=3):
                    key = (
                        ((x ^ w) + G + l) // 2,
                        (w + H + r) // 2,
                        ((x ^ W) + G + L) // 2,
                        (W + H + R) // 2,
                    )
                    nxt[key] += v
            states = nxt
        best = max(best, sum(states.values()))
    return best


def physical():
    lam = bisect_poly([-4, -2, 0, -3, 1], 3, 4)
    g = log2(lam / 2)
    k0 = (64 - 8 * g) / 7
    q0 = 34 - k0 - 4 * g
    rng = Random(48019)
    total = 0
    for h in (24, 32, 47, 63):
        n = 64 * h
        k = int(k0 * h)
        q = int(q0 * h)
        p = 30 * h + q
        ell = 10 * h - k
        E = 54 * h - k
        P = ((ell, 3 * h), (ell + 6 * h, k - 6 * h))
        assert P[-1][1] > 0
        I = 1 + (1 << (10 * h)) + (1 << E)
        mod = 1 << n
        K = pow(I, -1, mod)
        G = (mod - 1) // 3
        mask = (1 << p) - 1

        def piece(x, i, l):
            return (x >> i) % (1 << l)

        def key(y):
            return (
                y ^ (piece(y, ell, k) * ((1 << ell) + (1 << (ell + 27 * h))))
            ) & mask

        def carry(xs, i):
            return sum(x % (1 << i) for x in xs) >> i

        for _ in range(32):
            seed = rng.randrange(mod)
            fixed = key(seed)
            high = (I * seed) % mod & ~mask
            for _ in range(8):
                y = seed
                for i, l in P:
                    delta = rng.getrandbits(l) << i
                    y ^= delta ^ (delta << (27 * h))
                v = (I * y) & mask | high
                y = (K * v) % mod
                assert key(y) == fixed
                u = v ^ (v >> (30 * h)) ^ (v >> (60 * h))
                sh = (u + G) % mod
                z = sh ^ (sh >> (30 * h))
                right = (K * z) % mod
                for i, l in P:
                    M = (1 << l) - 1
                    j = i + 10 * h
                    U = piece(y, i, l)
                    Q = piece(seed, j, l)
                    assert (
                        piece(v, i, l) == U
                        and piece(v, j, l) == (U + Q + carry((y, y << (10 * h)), j)) & M
                    )
                    for s in (i, j):
                        pos = 30 * h + s
                        offset = (
                            piece(seed, pos, l)
                            + piece(y, pos - 10 * h, l)
                            + piece(y << E, pos, l)
                        )
                        assert (
                            piece(v, pos, l)
                            == (offset + carry((y, y << (10 * h), y << E), pos)) & M
                        )
                        w = piece(v, pos, l) ^ piece(v, 60 * h + s, l)
                        x = piece(v, s, l)
                        assert piece(z, s, l) == (
                            ((x ^ w) + piece(G, s, l) + carry((u, G), s)) & M
                        ) ^ ((w + piece(G, pos, l) + carry((u, G), pos)) & M)
                    assert (
                        piece(right, j, l)
                        == (
                            piece(z, j, l)
                            - piece(z, i, l)
                            - carry((right, right << (10 * h)), j)
                        )
                        & M
                    )
                    total += 1
    return k0, q0, total


def macro_check():
    # Direct per-macro multiplicity for the odd, low-output-linear second multiplier.
    n, a, b, k, q = 17, 8, 7, 2, 6
    ell = n - k - 2 * b
    lo = ell + k
    w = q - lo
    E = n - k - lo
    I = 1 + (1 << lo) + (1 << E)
    mod = 1 << n
    K = pow(I, -1, mod)
    G = sum(1 << i for i in range(0, n, 2))
    rng = Random(173)
    for _ in range(256):
        base = rng.randrange(mod) & ~(((1 << w) - 1) << lo)
        u0 = rng.randrange(1 << (n - 2 * a))
        count = Counter()
        for j in range(1 << w):
            y = base | (j << lo)
            v = I * y % mod
            v = (v % (1 << (2 * a))) | (((v >> a) ^ u0) % (1 << (n - 2 * a)) << (2 * a))
            u = v ^ (v >> a) ^ (v >> (2 * a))
            z = (u + G) % mod
            right = K * (z ^ (z >> a)) % mod
            c = right % (1 << q) & ~(((1 << k) - 1) << ell)
            count[c] += 1
        assert max(count.values()) <= 4
    return 256 * (1 << w)


def graphs(n, k, q):
    sys.path.insert(0, str(WAVES / "xsetseed_astra_w14_stridecarry"))
    from dispatch import counts, physical_graph, solve

    b = (27 * n + 32) // 64
    j = (10 * n + 32) // 64
    I = 1 + (1 << j) + (1 << (b + j + k + 1))
    ell = n - k - 2 * b
    G = sum(1 << i for i in range(0, n, 2))
    ab, bc, ca = physical_graph(n, k, q, I, G, 0x94D049BB133111EB % (1 << n))
    keep = [i for i in range(q) if not ell <= i < ell + k]

    def comp(x):
        return sum((x >> b & 1) << i for i, b in enumerate(keep))

    right, rel = defaultdict(set), defaultdict(set)
    for c, a in ca:
        right[a].add(comp(c))
    for b, c in bc:
        rel[b].add(comp(c))

    @cache
    def solve_tree(l, r):
        return counts(l, r, len(keep), ell)

    ti = [0] * 5
    for a, b in ab:
        y = solve_tree(frozenset(rel[b]), frozenset(right[a]))
        ti = [x + v for x, v in zip(ti, y)]
    print(
        "finite n,k,q; bottom bits; bottom-last fixed/adaptive:",
        n,
        k,
        q,
        ell,
        ti[-2:],
        flush=True,
    )
    solve(n, k, q, I, G)


def aligned_lp(n, k, q):
    from unittest.mock import patch

    sys.path.insert(0, str(WAVES / "xsetseed_astra_w13_activeedge"))
    from packing import physical_graph, solve
    from quotient import put

    b = (27 * n + 32) // 64
    lo = n - 2 * b
    w = q - lo
    E = n - k - lo
    assert w >= k

    def basis_in_window(rng, bits):
        out = []
        pivots = {}
        while len(out) < bits:
            v = rng.getrandbits(w) << lo if len(out) < k else rng.getrandbits(bits)
            if put(pivots, v):
                out.append(v)
        return out

    def graph(n, k, q, I, G, unused):
        with patch.dict(physical_graph.__globals__, basis=basis_in_window):
            return physical_graph(n, k, q, I, G, 1 + (1 << (n - 1)))

    I = 1 + (1 << lo) + (1 << E)
    G = sum(1 << i for i in range(0, n, 2))
    with patch.dict(solve.__globals__, physical_graph=graph):
        solve(n, k, q, I, G)


if __name__ == "__main__":
    nums = blocks((8, 16, 32, 64))
    print("self-collision numerators:", dict(nums), flush=True)
    mu = alternating_rate()
    k, q, total = physical()
    gamma = log2(bisect_poly([-4, -2, 0, -3, 1], 3, 4) / 2)
    ge = log2(mu) / 2 - 1
    eta = 5 - log2(nums[64]) / 64
    print(
        "physical windows, rate, digit records, triangle upper, random-chart packing upper:",
        total,
        eta,
        64 - k + eta * (4 * k - 30),
        64 - k + 4 * (ge - gamma),
        34 + 3 * k + 4 * (ge - gamma),
        flush=True,
    )
    low = bottom_block(64)
    assert low == 4685982316403101223514954685720176487774890626560
    print(
        "certified exponent floors at one million:",
        exponent_certificates(nums[64], low),
    )
    H = eta * (k - 3) + (3 - log2(low) / 64) * (10 - k)
    print(
        "bottom numerator, joint exponent, aligned packing lower, macro words:",
        low,
        H,
        34 + 4 * k - q + 2 * H,
        macro_check(),
        flush=True,
    )
    for n in (13, 15, 17):
        kk, qq = round(k * n / 64), round(q * n / 64)
        graphs(n, kk, qq)
        aligned_lp(n, kk, qq)
