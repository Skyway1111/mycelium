"""Check the short-inverse quotient filter on enumerable cover edges and full-word completions."""
from itertools import product
import random

import numpy as np


def cut(n, balanced=False):
    a, b = (30*n+32)//64, (27*n+32)//64
    k = (832*n+3200)//6400 if balanced else max(1, a//4)
    q = (2280*n+3200)//6400 if balanced else (23*n+32)//64
    return a, b, k, q


def high_options(y, offset, width, inv, tau):
    mask = (1 << width)-1
    data = inv * ((y >> offset) & mask)
    return ((data & mask) >> tau, ((data + inv - 1) & mask) >> tau)


def predictions(y, n, a, b, q, inv, stride):
    start = n-2*b
    tau = (inv-1).bit_length()
    width = q-start
    mask = (1 << (width-tau))-1
    for lo, hi in product(high_options(y, start, width, inv, tau),
                          high_options(y, a+start, width, inv, tau)):
        for c, e in product(range(2), repeat=2):
            yield (((lo ^ hi) + (stride >> (start+tau)) + c)
                   ^ (hi + (stride >> (a+start+tau)) + e)) & mask


def all_cover(n, inv, stride):
    a, b, _, q = cut(n)
    p, s, start = a+q, n-2*a, n-2*b
    width = q-start
    tau = (inv-1).bit_length()
    assert 0 <= tau < width <= 6
    first = pow(inv, -1, 1 << n)
    small = (1 << s)-1
    tails = (1 << (q-s))-1
    expected = 0
    for low in range(1 << s):
        shorts = {(((low ^ mid)+stride) ^ (mid+(stride >> a)+carry)) & small
                  for mid in range(1 << s) for carry in (0, 1)}
        x = np.arange(low, 1 << p, 1 << s, dtype=np.int64)
        y = (first*x) & ((1 << p)-1)
        possible = np.zeros(len(x), dtype=np.uint64)
        for tag in predictions(y, n, a, b, q, inv, stride):
            possible |= np.left_shift(np.uint64(1), tag.astype(np.uint64))
        upper = x >> (a+s)
        lower = (x >> s) ^ upper
        for original, c, e in product(sorted(shorts), range(2), range(2)):
            suffix = ((lower+(stride >> s)+c) ^ (upper+(stride >> (a+s))+e)) & tails
            raw_short = (suffix << s) | original
            short_y = (first*raw_short) & ((1 << q)-1)
            high = (raw_short >> (start+tau)) & ((1 << (width-tau))-1)
            short_options = high_options(short_y, start, width, inv, tau)
            assert np.all((short_options[0] == high) | (short_options[1] == high))
            assert np.all((possible >> high.astype(np.uint64)) & 1)
            expected += len(x)
    return expected


def xor_inverse(w, shift, n):
    while shift < n:
        w ^= w >> shift
        shift *= 2
    return w


def completions(n, inv, balanced):
    rng = random.Random((n << 16) + (inv & 65535))
    a, b, k, q = cut(n, balanced)
    start = n - 2*b
    width = q-start
    tau = (inv-1).bit_length()
    assert 0 <= tau < width and n-2*a <= start
    assert q <= n-k-b and a+start >= n-b and a+q <= n-k
    first = pow(inv, -1, 1 << n)
    mask = (1 << n)-1
    fixed = (1 << (n-k))-1
    for _ in range(256):
        u, stride, second = rng.getrandbits(n), rng.getrandbits(n), rng.getrandbits(n)|1
        ys = []
        for v in (u, (u+stride)&mask):
            y = first*(v ^ (v >> a)) & mask
            output = second * (y ^ (y >> b)) & mask
            completion = (output & fixed) | (rng.getrandbits(k) << (n-k))
            canonical = xor_inverse((pow(second, -1, 1 << n)*completion)&mask, b, n)
            ys.append(canonical)
        long = set(predictions(ys[0], n, a, b, q, inv, stride))
        short = set(high_options(ys[1], start, width, inv, tau))
        truth = (u+stride)&mask
        tag = ((truth ^ (truth >> a)) >> (start+tau)) & ((1 << (width-tau))-1)
        assert tag in long & short
    return width-tau


if __name__ == '__main__':
    for n in (16, 20, 24):
        stride = 0x9e3779b97f4a7c15 & ((1 << n)-1)
        for inv in (1, 3):
            print('cover', n, inv, all_cover(n, inv, stride))
    for n, inv in ((64, 9), (128, 65), (256, (1 << 19)+1)):
        for balanced in (False, True):
            print('completions', n, inv, balanced, completions(n, inv, balanced), 256)
