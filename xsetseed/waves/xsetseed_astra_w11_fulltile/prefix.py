"""Modular 2/3-window prefix counts with both carry boundary conventions."""
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product
from math import log2
import json
import sys


@cache
def letter(lanes, left, right, diff):
    # A mask letter supplies the sign in each lower lane. Top bits have no mask.
    trans = []
    for carry in range(1 << lanes):
        ends = 0
        for x, y in product(range(2), repeat=2):
            new = parity = 0
            for j in range(lanes):
                z = (y ^ (right >> j & 1)) - (x ^ (left >> j & 1)) - (carry >> j & 1)
                parity |= (z & 1) << j
                new |= (z < 0) << j
            if parity == diff:
                ends |= 1 << new
        trans.append(ends)
    return tuple(trans)


@cache
def successors(lanes, state, reverse=False):
    out = Counter()
    for a, b, d in product(range(0, 1 << lanes, 2), range(0, 1 << lanes, 2), range(1 << lanes)):
        rows = letter(lanes, a, b, d)
        if reverse:
            end = sum(1 << i for i, t in enumerate(rows) if t & state)
        else:
            end = 0
            for i, t in enumerate(rows):
                if state >> i & 1:
                    end |= t
        if end:
            out[end] += 1
    return out


def advances(counts, lanes, reverse=False):
    out = Counter()
    for s, weight in counts.items():
        for t, freq in successors(lanes, s, reverse).items():
            out[t] += weight * freq
    return out


def modular(r, lanes):
    # In transformed coordinates, r low bits on top and r-1 in all lower lanes.
    matrix = ((10, 2), (6, 8)) if lanes == 2 else ((52, 4), (66, 20))
    if r == 0:
        return Fraction(1)
    u, v = 1, 0
    for _ in range(r - 1):
        u, v = u * matrix[0][0] + v * matrix[1][0], u * matrix[0][1] + v * matrix[1][1]
    types = 1 << (lanes - 1)
    return Fraction(2 * (u + v), types ** (2 * (r - 1)) * (1 << (lanes * r)))


def direct(r, c):
    size = 1 << r
    lower = size >> c
    count = 0
    for a, b, aa, bb in product(range(size), range(lower), range(size), range(lower)):
        support = {((v-u) % size, ((v ^ aa)-(u ^ a)) % size,
                    (((v >> c) ^ bb)-((u >> c) ^ b)) % lower)
                   for u in range(size) for v in range(size)}
        count += len(support)
    return Fraction(count, (size * lower) ** 2 * size ** 2 * lower)


def physical_prefix(r, c):
    counts = {1: 1}
    den = 1
    for i in range(r):
        lanes = 2 if i < c else 3
        counts = advances(counts, lanes)
        den <<= 3 * lanes - 2
    return Fraction(sum(counts.values()), den)


def analyze(limit):
    for lanes in (2, 3):
        bits = 3 * lanes - 2
        all_states = (1 << (1 << lanes)) - 1
        fwd, rev = {1: 1}, {all_states: 1}
        for r in range(1, limit + 1):
            fwd = advances(fwd, lanes)
            rev = advances(rev, lanes, True)
            den = 1 << (bits * r)
            p, hi = Fraction(sum(fwd.values()), den), Fraction(sum(rev.values()), den)
            assert p == modular(r, lanes)
            assert p == Fraction(sum(w for s, w in rev.items() if s & 1), den)
            assert p <= hi <= (1 << lanes) * p
            if r <= 2:
                assert p == direct(r, r if lanes == 2 else 0)
            print(json.dumps(dict(lanes=lanes, r=r, low=str(p), high_free=str(hi),
                                  low_live=sum(fwd.values()), words=den,
                                  free_high_live=sum(rev.values()), low_bits=-log2(p))))
    for k, c in ((2, 1), (3, 1), (9, 0), (10, 0), (11, 1), (15, 5)):
        p = physical_prefix(k, c)
        if k <= 3:
            assert p == direct(k, c)
        print(json.dumps(dict(k=k, clipped=c, density=str(p), rejection_bits=-log2(p))))


if __name__ == "__main__":
    analyze(int(sys.argv[1]) if len(sys.argv) > 1 else 15)
