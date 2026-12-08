"""Absorb the upper inverse-shift hole using a short odd modular dilation."""
from functools import cache
from planner import shifts
from geometry import det, lll


def centered(x, modulus):
    return (x + modulus // 2) % modulus - modulus // 2


def parameters(n, k1, q=1):
    if not k1 & 1 or not q & 1:
        raise ValueError('the multiplier and dilation must be odd')
    a, b = shifts(n)
    d = centered(q * pow(k1, -1, 1 << b), 1 << b)
    height = max(n-a+(abs(q)-1).bit_length(), n-b+(abs(d)-1).bit_length())
    g = max(0, min(b, n-2*b, (n-height)//3))
    return g, d, max(n-g, height+2*g)


def best_dilation(n,k1):
    _,b=shifts(n)
    return min((1,centered(k1,1<<b)),key=lambda q:(parameters(n,k1,q)[2],abs(q)))


@cache
def plan(n, k1, q=1, forced=None):
    g, d, _ = parameters(n, k1, q)
    if forced is not None:
        g = forced
    a, b = shifts(n)
    if not 0 <= g <= min(b, n-2*b) or 3*b < n:
        raise ValueError('the two-hole chart requires nonoverlapping complete holes')
    p = n-g
    modulus = 1 << p
    inverse = pow(k1, -1, modulus)
    width = (1 << g)-1
    hi, lo = p-b, p-2*b
    seen = (modulus-1) & ~((width << hi) | (width << lo))
    radius = abs(q)*2*((1 << (n-a))-1) + abs(d)*(width << hi)
    assert ((q*inverse-d) << hi) % modulus == 0
    ray = (q*inverse << lo) % modulus
    if width:
        basis = lll([[radius, ray*width], [0, modulus*width]])
        rows = [(x//radius, y//width) for x,y in basis]
        assert abs(det(rows)) == modulus
    else:
        rows = [(1, ray)]
    axes = []
    for multiplier, residue in rows:
        assert (multiplier*ray-residue) % modulus == 0
        reach = abs(multiplier)*radius + abs(residue)*width
        if reach < modulus//2 and multiplier*q % modulus:
            axes.append((abs(multiplier*q) % modulus, (reach-1).bit_length()))
    return [(g, (seen, axes or [(1,p)], []))]
