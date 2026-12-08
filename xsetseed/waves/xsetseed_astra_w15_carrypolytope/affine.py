"""Exact restriction sieve for signed weighted affine-subspace comparisons at width nine."""

from collections import Counter
from functools import cache


def members(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


@cache
def space(n):
    full = (1 << (1 << n)) - 1
    half = []
    for v in range(1, 1 << n):
        pos = sum(1 << i for i in range(1 << n) if (v & i).bit_count() % 2)
        half.extend((full ^ pos, pos))
    return full, tuple(half)


@cache
def hull(mask):
    if not mask:
        return 0
    points = iter(members(mask))
    root = next(points)
    piv = {}
    for p in points:
        u = p ^ root
        while u and u.bit_length() in piv:
            u ^= piv[u.bit_length()]
        if u:
            piv[u.bit_length()] = u
    span = [root]
    for v in piv.values():
        span += [x ^ v for x in span]
    return sum(1 << x for x in span)


def flat(u):
    return not u or (u.bit_count().bit_count() == 1 and hull(u) == u)


@cache
def union_sizes(d):
    return {
        2**a + 2**b - c
        for a in range(d)
        for b in range(d)
        for c in [0, *[2**k for k in range(min(a, b) + 1)]]
    }


def union2(u, d):
    if flat(u):
        return True
    if u.bit_count() not in union_sizes(d):
        return False
    _, halves = space(d)
    for h in halves:
        c = u & h
        if not c or not flat(c):
            continue
        # If the second flat crosses h, its other half is one translate of c.
        if hull(u ^ c) & ~u == 0:
            return True
        first = next(members(c))
        covered = 0
        for x in members(u & ~h):
            if covered >> x & 1:
                continue
            other = sum(1 << (y ^ x ^ first) for y in members(c))
            covered |= other
            if other & ~u == 0 and hull(u ^ (c | other)) & ~u == 0:
                return True
    return False


@cache
def two(u, d):
    full, _ = space(d)
    for s in (u, u ^ full):
        if flat(hull(s) ^ s) or union2(s, d):
            return True
    return False


def restrict(u, sub):
    # Sorted points of a binary affine flat are affine coordinates (free nonpivot bits).
    return sum(((u >> x) & 1) << i for i, x in enumerate(members(sub)))


def candidates(d, soft, limit=None):
    full, half = space(d)
    allowed = [full ^ h for h, ok in zip(half, soft) if ok]
    required = [h for h, ok in zip(half, soft) if not ok]
    pool = {full}
    for h in allowed:
        new = {v & h for v in pool}
        pool.update(v for v in new - pool if v and all(v & g for g in required))
        if limit and len(pool) > limit:
            return None
    return sorted(pool - {full})


def distinguish(u, full, flats, k):
    if not u or u == full:
        return True
    # A Boolean decoder is a relaxation of a real nonnegative affine score.
    patterns = {}
    for i in members(full):
        label = sum(((a >> i) & 1) << j for j, a in enumerate(flats))
        if label in patterns and patterns[label] != (u >> i & 1):
            return False
        patterns[label] = u >> i & 1
    plus = [p for p, s in patterns.items() if s]
    minus = [p for p, s in patterns.items() if not s]
    diff = sorted({p ^ q for p in plus for q in minus}, key=int.bit_count)

    def solve(active, left):
        if not active:
            return True
        if not left:
            return False
        return any(
            solve([x for x in active if not x >> j & 1], left - 1)
            for j in members(active[0])
        )

    return solve(diff, k)


def main():
    u = sum(1 << x for x in range(256) if not x & (x >> 1))
    full, hs = space(8)
    seven, h7 = space(7)
    soft3 = []
    hist = Counter()
    for h in hs:
        s = restrict(u, h)
        choices = [two(restrict(s, g), 6) for g in h7]
        fs = candidates(7, choices, 128)
        ok = fs is None or distinguish(s, seven, fs, 3)
        hist[ok] += 1
        soft3.append(ok)
    fs = candidates(8, soft3)
    result = distinguish(u, full, fs, 4)
    print(
        "7-flat restrictions, allowed top comparisons, Boolean relaxation feasible",
        dict(hist),
        len(fs),
        result,
        flush=True,
    )
    assert hist[False] == 501 and len(fs) == 9 and not result
    assert all(f.bit_count() == 128 for f in fs)
    assert not any(two(restrict(u, h), 7) for h in hs)
    partitions = 0
    for a in range(1, 256):
        for b in range(a + 1, 256):
            if a ^ b < b:
                continue
            partitions += 1
            assert not all(
                two(restrict(u, hs[2 * a - 2 + i] & hs[2 * b - 2 + j]), 6)
                for i in (0, 1)
                for j in (0, 1)
            )
    assert partitions == 10795
    import numpy as np

    x = np.arange(256)
    s = ((x & (x >> 1)) == 0).astype(np.int16)
    ranks = Counter()
    min_boundary = 256
    for i in range(1, 256):
        boundary = u & ~sum(1 << int(j) for j in x[s[x ^ i] != 0])
        ranks[hull(boundary).bit_count().bit_length() - 1] += 1
        min_boundary = min(min_boundary, boundary.bit_count())
    exceptional = []
    for i in range(1, 256):
        for j in range(i + 1, 256):
            if not np.any(s + s[x ^ i] + s[x ^ j] + s[x ^ i ^ j] == 1):
                exceptional.append((i, j))
    assert ranks == {8: 243, 7: 10, 5: 2} and min_boundary == 13
    assert exceptional == [(1, 2), (1, 3), (2, 3), (64, 128), (64, 192), (128, 192)]
    print(
        "periods: 6-flat partitions, boundary ranks, minimum boundary, exceptional direction pairs",
        partitions,
        dict(ranks),
        min_boundary,
        exceptional,
    )


if __name__ == "__main__":
    main()
