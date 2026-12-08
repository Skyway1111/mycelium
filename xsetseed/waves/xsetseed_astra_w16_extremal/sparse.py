"""Hereditary numerical rank, binary column circuits and integral erasure certificates."""

from pathlib import Path
from random import Random
import sys
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "xsetseed_astra_w10_frontier")
)
from sparse_four import carry, walsh, smallest_indices


def repeat(r, z, last=64, edits=12):
    ok, sp = carry(r)
    n = len(ok)
    D = int(ok.sum())
    corr = walsh(sp * sp) // n
    K = z - last + 1 - edits
    top = int(np.partition(corr, n - z)[-z:].sum())
    ids = np.arange(n)
    regs = np.flatnonzero((D - corr) * K <= top)
    fails = []
    checked = 0
    difficult = 0
    for d in map(int, regs):
        if d == 0 or d > int(f"{d:0{r - 1}b}"[::-1], 2):
            continue
        de = ok ^ ok[ids ^ d]
        occ = walsh(walsh(de.astype(np.int64)) * sp) // n
        checked += 1
        if int(np.partition(occ, n - z)[-z:].sum()) < int(de.sum()) * K:
            continue
        difficult += 1
        wt = de.astype(float)
        for trial in range(120):
            q = np.rint(4096 * wt).astype(np.int64)
            occ = walsh(walsh(q) * sp) // n
            i = smallest_indices(-occ, z)
            if int(occ[i].sum()) < int(q.sum()) * K:
                break
            a = np.zeros(n, dtype=np.int64)
            a[i] = 1
            grad = walsh(walsh(a) * sp) // n
            wt[de] *= np.exp(-0.04 * (grad[de] - grad[de].min()))
            wt /= wt.max()
        else:
            fails.append(d)
    return checked, difficult, fails


def closures(t):
    n = 1 << t
    S = [x for x in range(n) if not x & (x >> 1)]
    neigh = [0] * n

    def nb(x):
        if not neigh[x]:
            neigh[x] = int.from_bytes(bytes_for(x), "little")
        return neigh[x]

    def bytes_for(x):
        a = bytearray(n // 8)
        for v in S:
            i = v ^ x
            a[i // 8] |= 1 << (i % 8)
        return a

    H = {}
    # Inseparable triples have every pair of distinct mismatch starts within two of the other operand's starts.
    for d in range(1, n):
        low = (d & -d).bit_length() - 1
        top = d.bit_length() - 1
        if top - low > 5:
            continue
        union = nb(0) | nb(d)
        l = max(0, low - 5)
        u = min(t, top + 6)
        cand = range(0, 1 << (u - l))
        C = []
        for z in cand:
            z <<= l
            if z in (0, d):
                continue
            if (d | z).bit_length() - ((d | z) & -(d | z)).bit_length() > 6:
                continue
            if nb(z) & ~union == 0:
                C.append(z)
        if C:
            H[d] = set(C) | {0, d}
    return H


def triangular(t):
    n = 1 << t
    mask = (1 << n) - 1
    S = [v for v in range(n) if not v & (v >> 1)]
    nei = []
    for x in range(n):
        a = bytearray((n + 7) // 8)
        for v in S:
            i = x ^ v
            a[i // 8] |= 1 << (i % 8)
        nei.append(int.from_bytes(a, "little"))
    cand = list(range(n))
    Random(9321).shuffle(cand)
    left = mask
    witness = []
    while left:
        ans = None
        minimum = n + 1
        remain = []
        for i in cand:
            d = (nei[i] & left).bit_count()
            if d:
                remain.append(i)
                if d < minimum:
                    ans = i
                    minimum = d
        fresh = nei[ans] & left
        p = (fresh & -fresh).bit_length() - 1
        witness.append((ans, p))
        left &= ~nei[ans]
        cand = remain
    previous = 0
    for i, j in witness:
        assert nei[i] >> j & 1 and not (previous >> j & 1)
        previous |= nei[i]
    return len(witness)


def energy(r, z, witness, iterations=370):
    ok, f = carry(r)
    N = len(ok)
    D = int(ok.sum())
    c = walsh(f * f) // N
    b = z - 63
    n4 = N * z // witness
    lower = b * z * D - 3 * (b - 3) * N - (b - 7) * n4
    y = np.zeros(N)
    v = np.full(N, z / N)
    best = 1 << 60
    for i in range(iterations):
        yy = np.rint(128 * y).astype(np.int64)
        assert yy.min() >= 0
        h = 128 * c + walsh(yy)
        best = min(best, z * int(np.partition(h, N - z)[-z:].sum()))
        if best < 128 * lower:
            break
        raw = v + 0.24 * (c + walsh(y)) / np.sqrt(N)
        lo, hi = float(raw.min() - 1), float(raw.max())
        for k in range(16):
            mid = (lo + hi) / 2
            if np.clip(raw - mid, 0, 1).sum() > z:
                lo = mid
            else:
                hi = mid
        nxt = np.clip(raw - hi, 0, 1)
        y = np.maximum(0, y - 0.8 * walsh(2 * nxt - v) / np.sqrt(N))
        y[0] = 0
        v = nxt
    return best, 128 * lower, n4


def score(r, m, p, steps=1400):
    ok, f = carry(r)
    N = len(ok)
    good, bad = np.flatnonzero(ok), np.flatnonzero(~ok)
    blocks = [
        (good, 3, len(good)),
        (good, 2, 4 * 19 + 5),
        (good, 1, 5),
        (good, 3, 1),
        (bad, 1, m + 4),
        (bad, 2, p + 4),
        (bad, 3, 4),
    ]
    root = np.sqrt(N)
    z = np.clip(f / 10, -1, 1)
    xs = [np.zeros(len(ids)) for ids, w, c in blocks]
    best = 0
    for it in range(steps + 1):
        if it % 10 == 0:
            h = walsh(np.rint(65536 * z).astype(np.int64))
            n = int(h[ok].sum())
            for ids, w, c in blocks:
                v = np.maximum(0, -h[ids])
                n -= w * int(np.partition(v, len(v) - c)[-c:].sum())
            best = max(best, n)
        h = walsh(z) / root
        bar = ok.astype(float)
        for i, (ids, w, c) in enumerate(blocks):
            raw = xs[i] - 0.2 * h[ids]
            x = np.clip(raw, 0, w)
            if x.sum() > w * c:
                lo, hi = 0, float(raw.max())
                for k in range(14):
                    v = (lo + hi) / 2
                    if np.clip(raw - v, 0, w).sum() > w * c:
                        lo = v
                    else:
                        hi = v
                x = np.clip(raw - hi, 0, w)
            bar[ids] += 2 * x - xs[i]
            xs[i] = x
        z = np.clip(z + 0.6 * walsh(bar) / root, -1, 1)
    return best, 65536 * N


if __name__ == "__main__":
    for t in range(8, 15):
        c = closures(t)
        a = 1 << (t - 2)
        assert c == {
            2: {0, 1, 2, 3},
            3: {0, 1, 2, 3},
            a: {0, a, 2 * a, 3 * a},
            3 * a: {0, a, 2 * a, 3 * a},
        }
    for r, z in [(13, 122), (14, 125), (15, 124)]:
        L = triangular(r - 1)
        hi, lo, n4 = energy(r, z, L)
        cnt, hard, fail = repeat(r, z)
        assert hi < lo and not fail
        print(
            "rank / whole / duplicated shifts:",
            r,
            z,
            L,
            n4,
            hi,
            lo,
            cnt,
            hard,
            flush=True,
        )
    for r, m, d, threshold in (
        (15, 123, 77, 1000),
        (15, 123, 123, 940),
        (14, 124, 124, 673),
    ):
        val, unit = score(r, m, d)
        assert 100 * val > threshold * unit
        print("Walsh:", r, m, d, val, unit, flush=True)
