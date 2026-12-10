"""Enumerate the merged-digit affine join, ordinary mixer triangles and mixed scan charges."""

from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

WAVES = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WAVES / "xsetseed_astra_w11_highoverlap"))
from quotient import ax, grid, put, split, unax, values
from physical import basis, combine, reduce

sys.path.insert(0, str(WAVES / "xsetseed_astra_w3_lll"))
from lattice import lll


def audit_join(n, kind, seed, slope, scale, planted):
    rng = Random(seed)
    mask = 2**n - 1
    a, b = (30 * n + 32) // 64, (27 * n + 32) // 64
    k = n - 2 * b
    m, N = 1 << (n - k), 1 << k
    s = n - k - 2 * b
    mod = 1 << (2 * b)
    res = rng.randrange(1, 2 ** max(1, 2 * b - a), 2) * rng.choice((-1, 1))
    inv = res * pow(scale * ((1 << b) - slope), -1, mod) % mod
    inv |= rng.getrandbits(n - 2 * b) << (2 * b)
    k1, k2, G = pow(inv, -1, mask + 1), rng.getrandbits(n) | 1, rng.getrandbits(n)
    if kind == "shared":
        G = 0
    ik2 = pow(k2, -1, mask + 1)

    def forward(u):
        return k2 * ax(k1 * ax(u, a) & mask, b) & mask

    def invert(x):
        return unax(inv * unax(ik2 * x & mask, b, n) & mask, a, n)

    seed0 = rng.getrandbits(n)
    origin = forward(seed0) | (forward((seed0 + G) & mask) << n)
    if not planted:
        origin ^= 1 << n
    if kind == "dense":
        basis0 = {}
        while len(basis0) < n:
            put(basis0, rng.getrandbits(2 * n))
        directions = list(basis0.values())
    elif kind == "singular":
        directions = [1 << (2 * i) for i in range(n)]
    else:
        directions = [(1 + (1 << n)) << i for i in range(n)]
    pivots = {}
    for v in directions:
        put(pivots, v)
    brute = {
        u
        for u in range(mask + 1)
        if not reduce(pivots, origin ^ (forward(u) | (forward((u + G) & mask) << n)))
    }
    shared, left, right, outer = split(directions, n, k)
    clear = (m - 1) ^ (((N - 1) << s) | ((N - 1) << (s + b)))

    def anchor(x):
        return scale * inv * (unax((ik2 * x) % m, b, n) & clear)

    radius = scale * 2 * ((1 << (n - a)) - 1) + ((N - 1) << s) * abs(res)
    index, neighbors = grid(
        m, radius, (scale * inv << s) % m, (N - 1) * (1 + abs(slope))
    )
    out = set()
    tried = 0
    for root in values(origin, outer):
        buckets = defaultdict(list)
        for l in values(0, left):
            buckets[index(anchor((root ^ l) & mask))].append(l)
        for h in values(0, right):
            for cell in neighbors(index(anchor((root ^ h) >> n) - scale * G)):
                for l in buckets.get(cell, ()):
                    for w in values(root ^ h ^ l, shared):
                        tried += 1
                        u = invert(w & mask)
                        if forward((u + G) & mask) == w >> n:
                            assert u not in out
                            out.add(u)
    assert out == brute
    return 1 << n, tried, len(out)


def physical_graph(n, k, q, inv, stride, k2):
    # Actual all-seed quotient relation, seeded surjective block maps and neighboring LLL cells.
    a, b = (30 * n + 32) // 64, (27 * n + 32) // 64
    p, bits = a + q, n - k
    mask, m = (1 << n) - 1, 1 << bits
    n0 = n - 2 * k
    rng = Random(811 + n)
    left, right = basis(rng, bits), basis(rng, bits)
    target = rng.getrandbits(n0)
    s = bits - 2 * b
    widths = [2 * ((1 << (n - a)) - 1), (1 << k) - 1, (1 << k) - 1]
    rays = [1, inv * (1 << s) % m, inv * (1 << (s + b)) % m]
    rows = [rays, [0, m, 0], [0, 0, m]]
    ll = lll([[v * t for v, t in zip(row, widths)] for row in rows])
    offs = [min(bits, (sum(map(abs, row)) - 1).bit_length()) for row in ll]
    counts = [m >> t for t in offs]
    mult = [row[0] // widths[0] for row in ll]

    def addr(value):
        return tuple((value * z % m) >> t for z, t in zip(mult, offs))

    def adjacent(x, y):
        return all(min((a - b) % d, (b - a) % d) <= 1 for a, b, d in zip(x, y, counts))

    def keys(t):
        ker = {}
        for j in range(bits, n):
            put(ker, unax(1 << j, b, n) % (1 << t))
        return lambda y: reduce(ker, y % (1 << t))

    B, C = keys(p), keys(q)
    inv2, first = pow(k2, -1, 1 << n), pow(inv, -1, 1 << n)

    def mid(u):
        return first * ax(u, a) & mask

    relation = {(B(mid(u)), C(mid((u + stride) & mask))) for u in range(mask + 1)}
    co = ((1 << k) - 1) * ((1 << s) + (1 << (s + b)))
    data = [(unax((x * inv2) % m, b, n)) % m for x in range(m)]
    A_B, A_C = {}, {}
    for block in range(1 << n0):
        ls = defaultdict(set)
        for w in values(combine(left[k:], block), left[:k]):
            y = data[w]
            ls[addr(inv * (y & ~co))].add(B(y))
        rs = [
            (addr(inv * (data[w] & ~co) - stride), C(data[w]))
            for w in values(combine(right[k:], block ^ target), right[:k])
        ]
        for key, bs in ls.items():
            cs = {c for z, c in rs if adjacent(key, z)}
            if cs:
                akey = len(A_B)
                A_B[akey], A_C[akey] = bs, cs
    return [
        {(a, b) for a, bs in A_B.items() for b in bs},
        relation,
        {(c, a) for a, cs in A_C.items() for c in cs},
    ]


def rotations(edges):
    # Parts cycle A,B,C. Return the six whole-input scan bills and triangles.
    fwd, rev = [], []
    for layer in edges:
        a, b = defaultdict(set), defaultdict(set)
        for x, y in layer:
            a[x].add(y)
            b[y].add(x)
        fwd.append(a)
        rev.append(b)
    cost = []
    for i in range(3):
        previous, following = rev[(i - 1) % 3], fwd[(i + 1) % 3]
        aa = bb = best = tri = 0
        for x, y in edges[i]:
            l, r = previous.get(x, ()), following.get(y, ())
            aa += len(l)
            bb += len(r)
            best += min(len(l), len(r))
            tri += len(set(l).intersection(r))
        cost.append((aa, bb, best, tri))
    assert len({t[-1] for t in cost}) == 1
    return cost


def bucket_scan(edges):
    costs = rotations(edges)
    parts = []
    for i in range(3):
        left, right = defaultdict(int), defaultdict(int)
        for _, x in edges[(i - 1) % 3]:
            left[x] += 1
        for x, _ in edges[i]:
            right[x] += 1
        parts.append(
            {
                x: (left[x].bit_length(), right[x].bit_length())
                for x in (left.keys() | right.keys())
            }
        )
    groups = []
    for i, layer in enumerate(edges):
        group = defaultdict(set)
        for x, y in layer:
            group[parts[i][x], parts[(i + 1) % 3][y]].add((x, y))
        groups.append(group)
    scans = tri = active = 0
    for p in product(*(set(d.values()) for d in parts)):
        sub = [groups[i].get((p[i], p[(i + 1) % 3]), set()) for i in range(3)]
        if all(sub):
            v = rotations(sub)
            scans += min(row[2] for row in v)
            tri += v[0][-1]
            active += 1
    assert tri == costs[0][-1]
    return [len(s) for s in edges], tri, [r[2] for r in costs], active, scans


def mixed_certificate(edges, bottom_bits):
    # Integral feasible dual packing and a 3-approximate edge cover on the true triangles.
    ab, bc, ca = edges
    rows = defaultdict(set)
    local = defaultdict(set)
    for b, c in bc:
        rows[b].add(c)
    for c, a in ca:
        local[a].add(c)
    ans = {}
    for i, rel in enumerate(edges):
        one = defaultdict(int)
        two = defaultdict(int)
        for z, x in edges[(i - 1) % 3]:
            one[x] += 1
        for y, z in edges[(i + 1) % 3]:
            two[y] += 1
        for x, y in rel:
            ans[i, x, y] = min(one[x], two[y])
    residual = ans.copy()
    packing = 0
    full_list_advice = 0
    witness_bill = 0
    prefixes = 0
    low = (1 << bottom_bits) - 1
    br = {b: {c & low for c in v} for b, v in rows.items()}
    cr = {a: {c & low for c in v} for a, v in local.items()}
    witnesses = []
    for a, b in sorted(ab):
        prefixes += len(cr.get(a, set()) & br.get(b, set()))
        hits = local[a] & rows[b]
        if hits:
            full_list_advice += len(local[a])
            witness_bill += len(hits) * len(local[a])
        for c in sorted(hits):
            keys = ((0, a, b), (1, b, c), (2, c, a))
            assert all(ans[k] > 0 for k in keys)
            gain = min(residual[k] for k in keys)
            packing += gain
            for k in keys:
                residual[k] -= gain
            witnesses.append(keys)
    tight = {k for k, val in residual.items() if val == 0 and ans[k] > 0}
    assert all(any(k in tight for k in tri) for tri in witnesses)
    cost = sum(ans[k] for k in tight)
    assert packing <= cost <= 3 * packing
    assert packing <= full_list_advice <= witness_bill
    return prefixes, packing, cost, full_list_advice, witness_bill


if __name__ == "__main__":
    totals = [0, 0, 0]
    cases = 0
    for n in (10, 12, 14, 16):
        for j, typ in enumerate(("dense", "singular", "shared")):
            for planted in (True, False):
                vals = audit_join(
                    n, typ, 1701 + n * 11 + j, (-1, 1, 3)[j], (1, 3, 1)[j], planted
                )
                totals = [a + b for a, b in zip(totals, vals)]
                cases += 1
    print(
        "complete affine comparisons, seeds, checked leaves, solutions", cases, *totals
    )
    for row in json.loads(
        (WAVES / "xsetseed_astra_w5_sparse" / "smoothing.json").read_text()
    ):
        n, k, q, inv = (row[x] for x in ("n", "k", "q", "inverse"))
        if n not in (12, 14, 16):
            continue
        for g in (0, 0x9E3779B97F4A7C15 % (1 << n)):
            edge = physical_graph(n, k, q, inv, g, 0x94D049BB133111EB % (1 << n))
            out = bucket_scan(edge)
            if g == 0:
                assert max(Counter(b for b, c in edge[1]).values()) == 1
            print("physical", n, k, q, g, *out)
            print(
                "mixed",
                n,
                g,
                *mixed_certificate(edge, n - k - 2 * ((27 * n + 32) // 64)),
            )

    from denominators import line

    for n, k, q, den, first, second in (
        (14, 1, 5, 7, 1, 2),
        (16, 2, 5, 13, 3, 1),
        (18, 2, 6, 17, 3, 2),
    ):
        a, b, inv, _, _ = line(n, den, first, second)
        mask = (1 << n) - 1
        graph = physical_graph(
            n, k, q, inv, 0x9E3779B97F4A7C15 & mask, 0x94D049BB133111EB & mask
        )
        counts, triangles, _, _, _ = bucket_scan(graph)
        print(
            "denominator chart",
            n,
            den,
            counts,
            triangles,
            *mixed_certificate(graph, n - k - 2 * b),
        )
