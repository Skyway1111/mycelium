"""Exact four-sparse subspace and Walsh certificates. All comparisons use integers."""
from fractions import Fraction

import numpy as np

from certify import walsh


def smallest_indices(values, k):
    threshold = np.partition(values, k-1)[k-1]
    first = np.flatnonzero(values < threshold)
    ties = np.flatnonzero(values == threshold)[:k-len(first)]
    return np.r_[first, ties]


def carry(r):
    masks = np.arange(1 << (r-1), dtype=np.int32)
    allowed = (masks & (masks >> 1)) == 0
    return allowed, walsh(allowed.astype(np.int64))


def group_cap(allowed, spectrum):
    n = len(allowed)
    degree = int(allowed.sum())
    sums = walsh(spectrum*spectrum)
    assert np.all(sums % n == 0)
    correlations = sums // n
    assert correlations[0] == degree and 0 <= correlations.min() and correlations.max() == degree
    totals = np.cumsum(np.sort(correlations)[::-1], dtype=np.int64)
    ray = next(t for t in range(1, n) if t*degree-int(totals[t-1]) > 8*n)
    cap = next(t for t in range(ray, n) if
               (t*degree - 16*n)*(t-ray+1) > t*int(totals[t-1]))
    return ray, cap, 4*(cap-1)


def certificate(r, steps, scale, start, tolerant=False):
    ok, sp = carry(r)
    n = len(ok)
    if tolerant:
        k = (2*n)//128 - int(ok.sum())
        assert k == 4111
        first, more = k, k
    else:
        ray, group, count = group_cap(ok, sp)
        print('group certificate', r, ray, group, count)
        first, more = 4, count+4
    bad = np.flatnonzero(~ok)
    z = np.clip(sp*start, -scale, scale)
    for j in range(steps+1):
        h = walsh(z)
        v = h[bad]
        top = bad[smallest_indices(v, first)]
        tail = top if tolerant else bad[smallest_indices(v, more)]
        if j == steps:
            break
        gradient = ok.astype(np.int32)
        gradient[ok & (h < 0)] += 9
        if tolerant:
            gradient[top[h[top] < 0]] += 10
            step = 8+2*j
        else:
            gradient[top[h[top] < 0]] += 3
            gradient[tail[h[tail] < 0]] += 3
            step = 5+j//3
        z = np.clip(z + walsh(gradient)//step, -scale, scale)
    assert int(np.abs(z).max()) <= scale
    a = int(h[ok].sum())
    e = int(np.maximum(-h[ok], 0).sum())
    f = int(np.maximum(-h[top], 0).sum())
    g = int(np.maximum(-h[tail], 0).sum())
    lower = a-9*e-(10*f if tolerant else 3*(f+g))
    denom = scale*n
    assert lower > 10*denom
    print('dual', r, 'tolerant' if tolerant else 'exact', steps, a, e, f, g,
          'numerator', lower, 'upper', 10*denom)
    if tolerant:
        threshold = -int(h[top].max())
        required = Fraction(lower-10*denom, 6*threshold)
        assert required > 2504
        print('unpaired zero requirement', threshold, required)


def sos_gate():
    ok, sp = carry(22)
    n = len(ok)
    for scale, edge_max in ((64, 1), (256, 4)):
        h = walsh(np.clip(sp, -scale, scale))
        a = int(h[ok].sum())
        e = int(np.maximum(-h[ok], 0).sum())
        worst = -h[~ok]
        worst.partition(len(worst)-4111)
        f = int(worst[-4111:].sum())
        lhs = a-(edge_max-1)*e-edge_max*f
        print('width 22 finite norm', edge_max, a, e, f, Fraction(lhs, n*scale))
        assert lhs > (36 if edge_max == 1 else 20)*n*scale


if __name__ == '__main__':
    certificate(20, 79, 12288, 32)
    certificate(21, 1, 12288, 32)
    certificate(22, 0, 12288, 24)
    certificate(22, 25, 4096, 6, tolerant=True)
    sos_gate()
