"""Exact punctured-cube dissection statistics. Independent word and carry oracles."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'xsetseed_astra_w13_fullcube'))
from cubes import K1, K2, parameters, physical, reverse


def data(n, kind, p):
    a, b, g = parameters(n, kind)
    d = round(n * (1 - 1 / (2 * 2 ** (113 / 128) - 1)) / 2)
    base, free, _ = physical(n, kind, d)
    bits = [j for j in range(n) if free >> j & 1]
    assert not free & (free >> a)
    mask = (1 << n) - 1
    ids = np.arange(1 << d, dtype=np.uint64)
    raw = np.full_like(ids, base)
    for j, bit in enumerate(bits):
        raw |= ((ids >> j) & 1) << bit
    cuts = [j*n//p for j in range(p+1)]
    owner = [((1 << ((j+1)*d//p)) - (1 << (j*d//p))) for j in range(p)]
    tid = np.zeros_like(ids)
    words = []
    for seed in (raw, (raw + g) & mask):
        y = K1 * (seed ^ (seed >> a)) & mask
        w = y ^ (y >> b)
        x = K2*w & mask
        words.append(x)
        middle = [(y[ids & part] - (y[0] if j else np.uint64(0))) & mask
                  for j, part in enumerate(owner)]
        final = [K2*(w & ((1 << t) - (1 << s))) & mask for s, t in zip(cuts, cuts[1:])]
        for terms, result, radices in [(middle, y, [p]*(p-1)), (final, x, range(1,p))]:
            # Rebuild each limb with its previous carry. The independent test uses prefixes.
            carry = np.zeros_like(ids)
            for i, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
                limb = (1 << (hi-lo)) - 1
                total = sum((term >> lo) & limb for term in terms) + carry
                assert np.array_equal(total & limb, (result >> lo) & limb)
                carry = total >> (hi-lo)
                if i < p-1:
                    assert np.array_equal(carry, sum(v & ((1 << hi)-1) for v in terms) >> hi)
                    radix = radices[i]
                    assert np.all(carry < radix)
                    tid = tid*radix + carry
    labels = words[0] ^ reverse(words[1], n)
    return d, ids, labels, tid


def solve(n, kind, p):
    d, ids, labels, tid = data(n, kind, p)
    order = np.argsort(tid, kind='stable')
    idx = ids[order]
    syn = labels[order]
    pop = np.diff(np.r_[0, np.flatnonzero(np.diff(tid[order]))+1, len(ids)])
    payload = (pop.astype('<u4').tobytes() + idx.astype('<u4').tobytes() + syn.astype('<u8').tobytes())
    out = subprocess.run([str(HERE/'.fiber'), str(d), str(p), str(n), str(len(pop))],
                         input=payload, capture_output=True, check=True).stdout.decode()
    for line in out.splitlines():
        print(n, kind, p, *line.split(), sep=',', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('job', choices=['build', 'audit'])
    ap.add_argument('width', nargs='*', type=int)
    ap.add_argument('--stride', choices=['prod','alt'], nargs='+', default=['prod','alt'])
    ap.add_argument('--lists', choices=[4,7], type=int, nargs='+', default=[4,7])
    args = ap.parse_args()
    if args.job == 'build':
        subprocess.run(['c++','-std=c++20','-O3','-march=native','-Wall','-Wextra',
                        str(HERE/'fiber.cpp'),'-o',str(HERE/'.fiber')], check=True,
                       env={**os.environ, 'TMPDIR':str(HERE)})
    else:
        print('n,stride,lists,metric,value,fibers,vertices,max_population',flush=True)
        for n in args.width or [*range(12,25),64]:
            for kind in args.stride:
                for p in args.lists:
                    solve(n, kind, p)
