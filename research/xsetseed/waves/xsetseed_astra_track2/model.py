"""Folded mixer, linear algebra, deterministic dense instances."""
import random

K1 = 0xBF58476D1CE4E5B9
K2 = 0x94D049BB133111EB
G = 0x9E3779B97F4A7C15

def parameters(n):
    return (1 << n)-1, (30*n+32)//64, (27*n+32)//64

def pair(u, n):
    mask, a, b = parameters(n)
    v = (u + G) & mask
    yl, yh = ((z ^ (z >> a))*K1 & mask for z in (u, v))
    wl, wh = (z ^ (z >> b) for z in (yl, yh))
    return yl, yh, wl, wh, wl*K2 & mask, wh*K2 & mask

def pivots(words):
    basis = {}
    for x in words:
        while x:
            p = x.bit_length()-1
            if p not in basis:
                basis[p] = x
                break
            x ^= basis[p]
    return basis

def dense(n, trial):
    rng = random.Random(4938971+100*n+trial)
    halves = []
    for _ in range(2):
        while True:
            rows = [rng.getrandbits(n) for _ in range(n)]
            if len(pivots(rows)) == n:
                halves.append(rows)
                break
    return [x | (y<<n) for x,y in zip(*halves)], rng.getrandbits(n)

def project(z, rows):
    return sum(((z&r).bit_count()%2)<<i for i,r in enumerate(rows))
