"""Exact three-limb NFA, determinized by output digits. Inputs are unsigned words."""
from collections import Counter
from functools import lru_cache


def mask(bits):
    return (1 << bits) - 1


def packed(c0, c1, e0, e1):
    return c0 + 2*c1 + 4*e0 + 8*e1


def boundaries(a, r, g, high):
    """One 256-bit relation per first r low digits of D."""
    m = mask(r)
    relations = [0] * (m + 1)
    for boundary in range(16):
        bc0, bc1, be0, be1 = ((boundary >> i) & 1 for i in range(4))
        for low in range(m + 1):
            h0 = low + (g & m)
            for mid in range(m + 1):
                h1 = mid + ((g >> a) & m) + bc0
                v0 = low ^ mid
                d0 = ((h0 ^ h1) - v0) & m
                z0 = v0 + d0
                for top in range(m + 1):
                    h2 = top + ((g >> (2*a)) & m) + bc1
                    z1 = (mid ^ top) + (high & m) + be0
                    z2 = top + ((high >> a) & m) + be1
                    if ((z1 ^ h1 ^ h2) | (z2 ^ h2)) & m:
                        continue
                    state = packed(h0 >> r, h1 >> r, z0 >> r, z1 >> r)
                    relations[d0] |= 1 << (16*boundary + state)
    return relations


@lru_cache(None)
def transitions(gl, gm, dh):
    tables = [[0]*16 for _ in range(2)]
    for state in range(16):
        c0, c1, e0, e1 = ((state >> i) & 1 for i in range(4))
        for x in range(2):
            for y in range(2):
                h0, h1 = x + gl + c0, y + gm + c1
                if (y + dh + e1 - h1) & 1:
                    continue
                v = x ^ y
                d = (h0 ^ h1 ^ v ^ e0) & 1
                dest = packed(h0 >> 1, h1 >> 1, (v+d+e0) >> 1, (y+dh+e1) >> 1)
                tables[d][state] |= 1 << dest
    return tables


@lru_cache(65536)
def step(rel, gl, gm, dh, d):
    table = transitions(gl, gm, dh)[d]
    result = 0
    while rel:
        low = rel & -rel
        i = low.bit_length() - 1
        result |= table[i & 15] << (i & ~15)
        rel -= low
    return result


DIAGONAL = sum(1 << (17*i) for i in range(16))


def calculate(n, a, g, bitmap=False):
    r, modulus = n - 2*a, 1 << n
    assert 0 <= r <= a
    g %= modulus
    w = 2*mask(n-a)
    # Each high limb is processed once, including a wrapped window.
    first = ((g-w) % modulus) >> a
    blocks = min(1 << (n-a), ((((g-w) & mask(a)) + 2*w) >> a) + 1)
    count = 0
    support = bytearray(1 << (n-a+2)) if bitmap else None
    for offset in range(blocks):
        h = (first + offset) & mask(n-a)
        base = boundaries(a, r, g, h)
        pop = Counter(base)
        words = base if bitmap else None
        for j in range(r, a):
            digits = (g >> j & 1, g >> (a+j) & 1, h >> j & 1)
            new = Counter()
            ids = {}
            for rel, multiplicity in pop.items():
                pair = [step(rel, *digits, d) for d in (0, 1)]
                ids[rel] = pair
                for dest in pair:
                    new[dest] += multiplicity
            if bitmap:
                words = [ids[v][d] for d in (0, 1) for v in words]
            pop = new
        count += sum(k for rel, k in pop.items() if rel & DIAGONAL)
        if bitmap:
            for low, rel in enumerate(words):
                if rel & DIAGONAL:
                    support[((h << a) + low) & (len(support)-1)] = 1
    if bitmap:
        assert sum(support) == count
    return count, support


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('n', type=int)
    parser.add_argument('g', type=lambda x:int(x,0), nargs='?', default=0x9e3779b97f4a7c15)
    args = parser.parse_args()
    print(calculate(args.n, (30*args.n+32)//64, args.g)[0])
