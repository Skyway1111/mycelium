"""Compare stride-profile lattice joins, exact active requests, and complete seed answers."""

from collections import defaultdict
from itertools import product
from math import log2
from pathlib import Path
from random import Random
import sys

WAVES = Path(__file__).resolve().parents[1]
for path in (
    "xsetseed_astra_w11_highoverlap",
    "xsetseed_astra_w3_lll",
    "xsetseed_astra_w12_twosided",
):
    sys.path.insert(0, str(WAVES / path))
from quotient import ax, unax, put, values, split
from physical import reduce as reduce_word
from lattice import lll
from denominators import line


def grid(mod, rays, bounds):
    dim = len(rays)
    basis = [rays] + [[mod * int(i == j) for j in range(dim)] for i in range(1, dim)]
    red = lll([[x * d for x, d in zip(row, bounds)] for row in basis])
    shifts = [
        min(mod.bit_length() - 1, (sum(map(abs, row)) - 1).bit_length()) for row in red
    ]
    bins = [mod >> s for s in shifts]
    multipliers = [row[0] // bounds[0] for row in red]

    def address(v):
        return tuple(v * r % mod >> s for r, s in zip(multipliers, shifts))

    def nearby(addr):
        return product(
            *(sorted({(x + d) % h for d in (-1, 0, 1)}) for x, h in zip(addr, bins))
        )

    return address, nearby


def check(n, k, q, inv, stride, kind, seed):
    rng = Random(seed)
    mask = (1 << n) - 1
    a, b = (30 * n + 32) // 64, (27 * n + 32) // 64
    p, s, ell = a + q, n - 2 * a, n - k - 2 * b
    assert 0 <= ell and ell + k <= q <= n - k - b and p <= n - k
    m, mod = 1 << (n - k), 1 << q
    first = pow(inv, -1, mask + 1)
    second = 0x94D049BB133111EB & mask
    second_inv = pow(second, -1, mask + 1)
    cutmask = ((1 << k) - 1) << ell
    starts = [s] + [
        i
        for i in range(s + 1, q)
        if any((stride >> (i + a0) ^ stride >> (i + a0 - 1)) & 1 for a0 in (0, a))
    ]
    runs = list(zip(starts, starts[1:] + [q])) if s < q else []
    keep = (m - 1) ^ cutmask ^ (cutmask << b)

    def tag(bits):
        piv = {}
        for i in range(n - k, n):
            put(piv, unax(1 << i, b, n) % (1 << bits))
        return lambda w: reduce_word(piv, w % (1 << bits))

    B, C = tag(p), tag(q)

    def forwards(u):
        y = (first * ax(u, a)) & mask
        return second * ax(y, b) & mask

    def invert(x):
        return unax(inv * unax(x * second_inv & mask, b, n) & mask, a, n)

    # The same boundary-state cover as 5C, independent of chart and target.
    states = defaultdict(set)
    for lo, hi, cy in product(range(1 << s), range(1 << s), range(2)):
        l = lo + (stride % (1 << s))
        h = hi + (stride >> a) % (1 << s) + cy
        states[lo ^ hi].add((l >> s, h >> s, (l ^ h) % (1 << s)))
    cover = set()
    profiles = defaultdict(set)
    for v in range(1 << p):
        bl = B(first * v)
        mid = (v >> a) & (mod - 1)
        low = (v ^ mid) & (mod - 1)
        lengths = []
        for start, end in runs:
            longest = 0
            for val, g in ((low, stride), (mid, stride >> a)):
                d = 0
                while start + d < end and ((val >> (start + d)) ^ (g >> start)) & 1:
                    d += 1
                longest = max(longest, min(end - start, d + 1))
            lengths.append(longest)
        profiles[bl].add(tuple(lengths))
        for carry1, carry2, lowv in states[v % (1 << s)]:
            l = (low >> s) + ((stride >> s) % (1 << (q - s))) + carry1
            h = (mid >> s) + ((stride >> (a + s)) % (1 << (q - s))) + carry2
            z = lowv | (((l ^ h) % (1 << (q - s))) << s)
            cover.add((bl, C(first * z)))
    for u in range(mask + 1):
        assert (B(first * ax(u, a)), C(first * ax((u + stride) & mask, a))) in cover

    g0, neighbors = grid(
        m,
        [1, inv << ell, inv << (ell + b)],
        [2 * ((1 << (n - a)) - 1), (1 << k) - 1, (1 << k) - 1],
    )
    gs = {}
    for pro in set.union(*profiles.values()):
        # The bottom raw discrepancy and first run occupy adjacent bit intervals.
        low = s + (pro[0] if pro else 0)
        gs[pro] = grid(
            mod,
            [1, inv << ell, *[1 << i for i, _ in runs[1:]]],
            [max(1, (1 << low) - 1), (1 << k) - 1, *[(1 << d) - 1 for d in pro[1:]]],
        )
    plant = rng.randrange(mask + 1)
    origin = forwards(plant) | (forwards((plant + stride) & mask) << n)
    if kind == "dense":
        piv = {}
        while len(piv) < n:
            put(piv, rng.getrandbits(2 * n))
        dirs = list(piv.values())
    elif kind == "shared":
        dirs = [(1 + (1 << n)) << i for i in range(n)]
    else:
        dirs = [1 << (2 * i) for i in range(n)]
    full = {}
    for v in dirs:
        put(full, v)
    brute = {
        u
        for u in range(mask + 1)
        if not reduce_word(
            full, origin ^ (forwards(u) | (forwards((u + stride) & mask) << n))
        )
    }
    shared, left, right, outer = split(dirs, n, k)
    seen = set()
    wedges = probes = tris = active = leaves = 0
    for root in values(origin, outer):
        bs, cs = (
            defaultdict(lambda: defaultdict(list)),
            defaultdict(lambda: defaultdict(list)),
        )
        for x in values(0, left):
            y = unax(((root ^ x) * second_inv) % m, b, n)
            bs[g0(inv * (y & keep))][B(y)].append(x)
        for z in values(0, right):
            y = unax((((root ^ z) >> n) * second_inv) % m, b, n)
            for cell in neighbors(g0(inv * (y & keep) - stride)):
                if cell in bs:
                    cs[cell][C(y)].append(z)
        for cell, lefts in bs.items():
            rights = cs[cell]
            expected = {(bl, c) for bl in lefts for c in rights if (bl, c) in cover}
            wedges += len(lefts) * len(rights)
            hits = set()
            groups = defaultdict(list)
            for bl in lefts:
                for pro in profiles[bl]:
                    groups[pro].append(bl)
            for pro, longs in groups.items():
                addr, near = gs[pro]
                tab = defaultdict(list)
                for c in rights:
                    tab[addr(inv * c)].append(c)
                for bl in longs:
                    # The short canonical quotient deletes its lone k-bit window.
                    key = inv * (bl & (mod - 1) & ~cutmask)
                    for idx in near(addr(key)):
                        for c in tab.get(idx, ()):
                            probes += 1
                            if (bl, c) in cover:
                                hits.add((bl, c))
            assert expected == hits
            tris += len(hits)
            active += len({bv for bv, _ in hits})
            for bl, c in hits:
                for x, z in product(lefts[bl], rights[c]):
                    for pair in values(root ^ x ^ z, shared):
                        leaves += 1
                        u = invert(pair & mask)
                        if forwards((u + stride) & mask) == pair >> n:
                            assert u not in seen
                            seen.add(u)
    assert seen == brute
    return (
        n,
        k,
        q,
        len(runs),
        len(cover),
        wedges,
        probes,
        tris,
        active,
        leaves,
        len(seen),
    )


def rates():
    lo, hi = 3, 4
    for _ in range(50):
        x = (lo + hi) / 2
        if x**4 - 3 * x**3 - 2 * x - 4 > 0:
            hi = x
        else:
            lo = x
    gamma = log2(x) - 1
    k = (64 - 8 * gamma) / 7
    q = 34 - k - 4 * gamma
    opt = (60 - 4 * gamma) / 7
    e = (k + 4 * (1 + gamma)) / 2
    for w in (34 + 3 * k, 49 + k):
        leaves = w + e - (q - k)
        print("degree, leaves, packing upper", e, leaves, leaves + w - (64 - k))
    for label, cut, prefix, coarse in (
        ("joint balanced", k, q, 49 + k),
        ("generic original balance", k, q, 34 + 3 * k),
        ("generic retuned", opt, 34 - opt - 4 * gamma, 34 + 3 * opt),
        ("generic fixed k", k, (8 + 5 * k - 4 * gamma) / 2, 34 + 3 * k),
    ):
        vals = 64 - cut, 30 + prefix + 4 * gamma, coarse + 4 + 2 * cut - prefix
        print(label, "k,q", cut, prefix, "build,cover,candidates", *vals)


def complete_instances():
    totals = [0] * 7
    for n, k, q, den, r1, r2 in [
        (12, 1, 4, 7, 1, 2),
        (14, 1, 5, 7, 1, 2),
        (16, 2, 6, 13, 3, 1),
        (18, 2, 7, 17, 3, 2),
    ]:
        a, b, I, *_ = line(n, den, r1, r2)
        for j, kind in enumerate(("dense", "shared", "singular")):
            s = n - 2 * a
            stride = (
                (1 << (n - 1)) | (1 << (a - 1)) | 3 | (1 << a)
                if j != 2
                else (0x9E3779B97F4A7C15 % (1 << n))
            )
            row = check(n, k, q, I, stride, kind, 71 + n + j)
            print(kind, *row, flush=True)
            totals = [u + v for u, v in zip(totals, row[4:])]
    print("totals", *totals)


def communication(n, k, q, t):
    # Distinct k-dimensional right kernels seen through a common left subspace.
    a, b = (30 * n + 32) // 64, (27 * n + 32) // 64
    ell = n - k - 2 * b
    short = [i for i in range(1, q) if not ell <= i < ell + k]
    assert t == 2 and len(short) >= 2 * k - t and ell >= 1
    W = [1 << i for i in short[:k]]
    fixed = [1 << i for i in short[k : 2 * k - t]]
    w = set(values(0, W))
    shapes = {frozenset((0, x, y, x ^ y)) for x in w - {0} for y in w - {0, x}}
    coarse, near = grid(
        1 << (n - k),
        [1, 1 << ell, 1 << (ell + b)],
        [2 * ((1 << (n - a)) - 1), (1 << k) - 1, (1 << k) - 1],
    )
    # Real covers at G=0, including the two incoming-carry states at bit a.
    s = n - 2 * a
    top = values(0, [unax(1 << i, b, n) % (1 << (a + q)) for i in range(n - k, n)])
    cut = ((1 << k) - 1) << ell
    for x in w:
        even = set()
        for lift in top:
            v = x ^ lift
            for hi in range(1 << s):
                low = (v ^ hi) % (1 << s)
                mid = (v >> a) % (1 << q)
                raw = (v ^ mid) % (1 << q)
                for carry in (0, 1):
                    updated = hi + carry
                    bottom = (low ^ updated) % (1 << s)
                    high = ((raw >> s) ^ ((mid >> s) + (updated >> s))) << (s)
                    c = (bottom | high) % (1 << q) & ~cut
                    if not (c & 1):
                        even.add(c)
        assert even == {x}
    for U in shapes:
        vec = list(U - {0})[:2]
        V = values(0, vec + fixed)
        assert len(V) == 1 << k
        for x in w:
            assert all(coarse(y) in near(coarse(x)) for y in V)
        assert set(V) & w == U and all((y & 1) == 0 for y in V)
    print("communication planes", n, k, len(shapes), "queries", len(w) * len(shapes))


def native():
    rng = Random(1313)
    n, k, q = 64, 8, 23
    a, b, I, *_ = line(n, 8191, 23, 31)
    s, ell, p = n - 2 * a, n - k - 2 * b, a + q
    first = pow(I, -1, 1 << n)
    shortmask = (1 << q) - 1
    cut = ((1 << k) - 1) << ell
    lifts = values(0, [unax(1 << i, b, n) % (1 << p) for i in range(n - k, n)])
    stride = (1 << 63) | (1 << 29) | 13 | (7 << a)
    states = defaultdict(set)
    for x, y, c in product(range(1 << s), range(1 << s), range(2)):
        lo = x + stride % (1 << s)
        hi = y + (stride >> a) % (1 << s) + c
        states[x ^ y].add((lo >> s, hi >> s, (lo ^ hi) % (1 << s)))
    short = [(x % (1 << ell)) | ((x >> ell) << (ell + k)) for x in range(1 << (q - k))]
    from functools import lru_cache

    @lru_cache(None)
    def lookup(d):
        addr, near = grid(1 << q, [1, I << ell], [(1 << (s + d)) - 1, (1 << k) - 1])
        table = defaultdict(list)
        for c in short:
            table[addr(I * c)].append(c)
        return addr, near, table

    cnt = hits = 0
    for _ in range(32):
        long = rng.getrandbits(p)
        row = set()
        differences = defaultdict(set)
        maxrun = 0
        for lift in lifts:
            v = I * (long ^ lift) % (1 << p)
            mid = (v >> a) & shortmask
            low = (v ^ mid) & shortmask
            for z in (mid, low):
                chunk = z >> s
                trailing = (chunk ^ (chunk + 1)).bit_length()
                maxrun = max(maxrun, min(q - s, trailing))
            for c1, c2, bot in states[v % (1 << s)]:
                y = bot | (((((low >> s) + c1) ^ ((mid >> s) + c2)) << s) & shortmask)
                key = first * y & shortmask & ~cut
                row.add(key)
                differences[(y - v) & shortmask].add(key)
        assert all(len(keys) <= 2 for keys in differences.values())
        addr, near, table = lookup(maxrun)
        candidate = {
            x
            for z in near(addr(I * (long & shortmask & ~cut)))
            for x in table.get(z, ())
        }
        assert row <= candidate
        cnt += len(candidate)
        hits += len(row)
    print(
        "native 64-bit cover rows, key pairs, grid candidates, true cover hits",
        32,
        32 * len(short),
        cnt,
        hits,
    )
    assert hits <= cnt < 32 * len(short)


if __name__ == "__main__":
    rates()
    complete_instances()
    communication(36, 4, 13, 2)
    communication(40, 5, 15, 2)
    native()
