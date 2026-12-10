"""Exact signed-displacement language for a three-limb shifted XOR and addition."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import argparse
import json

HERE = Path(__file__).resolve().parent
G = 0x9e3779b97f4a7c15
IDENTITY = tuple(1 << i for i in range(16))


def state(left, middle, carry):
    return 8 * left + 4 * middle + carry + 2


def digit_change(low, high, next_low, next_high):
    return next_high * (1 - 2 * next_low) - high * (1 - 2 * low)


def primitive(g, a, j):
    stages = [[0] * 16 for _ in range(2)]
    for cl, cm, carry, l, m in product(range(2), range(2), range(-2, 2), range(2), range(2)):
        new_l = l + (g >> j & 1) + cl
        new_m = m + (g >> (a + j) & 1) + cm
        delta = carry + digit_change(l, m, new_l & 1, new_m & 1)
        row = stages[delta & 1]
        row[state(cl, cm, carry)] |= 1 << state(new_l >> 1, new_m >> 1, delta // 2)
    return stages


def start_relations(n, a, g):
    r = n - 2 * a
    assert 1 <= r <= a
    # Addition carries entering lanes 1 and 2 are guessed, then enforced at the far seam.
    current = {(j, h, 0, j, h, 0, 0, 0) for j, h in product(range(2), repeat=2)}
    for i in range(r):
        new = set()
        for j, h, cl, cm, ch, x, low, high in current:
            for l, m, z in product(range(2), repeat=3):
                nl = l + (g >> i & 1) + cl
                nm = m + (g >> (a + i) & 1) + cm
                nz = z + (g >> (2 * a + i) & 1) + ch
                dl = digit_change(l, m, nl & 1, nm & 1)
                dh = digit_change(m, z, nm & 1, nz & 1)
                new.add((j, h, nl >> 1, nm >> 1, nz >> 1, x + ((l ^ m) << i),
                         low + (dl << i), high + (dh << i)))
        current = new
    roots = defaultdict(int)
    for j, h, cl, cm, _, x, low, high in current:
        carry, residue = divmod(low, 1 << r)
        source = state(cl, cm, carry)
        for end_carry in range(-2, 2):
            dest = state(j, h, end_carry)
            roots[x, residue, high + end_carry] |= 1 << ((source << 4) | dest)
    return roots


def relation_classes(n, a, g, max_sites=None, trace=False):
    r = n - 2 * a
    hist = {IDENTITY: 1}
    transfers = []
    for j in range(r, a if max_sites is None else min(a, r + max_sites)):
        stage = primitive(g, a, j)
        next_hist = Counter()
        curry = [{} for _ in stage]
        def apply(word, digit):
            if word not in curry[digit]:
                mask = word
                out = 0
                while mask:
                    bit = mask & -mask
                    out |= stage[digit][bit.bit_length() - 1]
                    mask ^= bit
                curry[digit][word] = out
            return curry[digit][word]
        dests = []
        for rel, count in hist.items():
            items = [tuple(apply(w, d) for w in rel) for d in range(2)]
            for item in items:
                next_hist[item] += count
            dests.append(items)
        idx = {v:i for i,v in enumerate(next_hist)}
        transfers.append([[idx[left],idx[right]] for left,right in dests])
        hist = next_hist
        if trace:
            print(j, len(hist), sum(hist.values()), flush=True)
    return hist, transfers


def packed(rel):
    return sum(mask << (16 * i) for i, mask in enumerate(rel))


def counts(n, a, g):
    r = n - 2 * a
    roots = start_relations(n, a, g)
    hist, transitions = relation_classes(n, a, g)
    final = [(packed(v), count) for v, count in hist.items()]
    totals = []
    for visible in range(r + 1):
        projected = defaultdict(int)
        for (x, residue, hi), start in roots.items():
            projected[x & ((1 << visible) - 1), residue, hi] |= start
        keys = Counter(projected.values())
        total = sum(mult * sum(num for relation,num in final if relation & test)
                    for test,mult in keys.items())
        totals.append(total)
    return totals, roots, hist, transitions


def brute(n, a, g):
    m = (1 << n) - 1
    r = n - 2 * a
    found = [set() for _ in range(r + 1)]
    for u in range(1 << n):
        v = (u + g) & m
        x, y = u ^ (u >> a), v ^ (v >> a)
        delta = (y - v) - (x - u)
        for k in range(r + 1):
            found[k].add((x % (1 << k), delta))
    return list(map(len, found))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--trace', type=int)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if args.trace:
        relation_classes(64, 30, G, args.trace, True)
    elif args.smoke:
        for a,r in ((3,1), (3,2), (4,3), (5,4)):
            n=2*a+r
            for g in (0,1,((1<<n)-1),G % (1<<n), 0x52a % (1<<n)):
                got, *_ = counts(n,a,g)
                assert got == brute(n,a,g),(n,g,got,brute(n,a,g))
                print(n,a,g,got)
