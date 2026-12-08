"""Exact four-point hypercontractivity and all-length Fibonacci rectangle dual."""
from fractions import Fraction as Q
from math import comb
import argparse

B = Q(23, 50)
LAMBDA = 1 - B


def times(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i+j] += x*y
    return out


def power(a, n):
    out = [1]
    for _ in range(n):
        out = times(out, a)
    return out


def two_values(k, exponent):
    # k copies of (1+x)^exponent and 4-k copies of 1.
    return [4] + [k*comb(exponent, j) for j in range(1, exponent+1)]


def four_point():
    num, den = LAMBDA.as_integer_ratio()
    for k in range(1, 4):
        m, s = two_values(k, 5), two_values(k, 10)
        quad = [4*num*y + (den-num)*x for y,x in zip(s, times(m, m))]
        poly = [64*den**4*x-y for x,y in zip(power(two_values(k,8),5),power(quad,4))]
        assert poly[:2] == [0,0] and all(x >= 0 for x in poly)
        print(f'four-point k={k}: {len(poly)} nonnegative coefficients; x^2={poly[2]}')


def moments(length):
    h = [Q(1), 1-B]
    while len(h) <= length:
        h.append(h[-1]-B*h[-2])
    return h


def all_lengths():
    for r,h in enumerate(moments(3)[1:],1):
        assert h*h <= LAMBDA**(r+1)
    amplitude = 1 + (Q(1,2)-B)**2/(B-Q(1,4))
    assert B < LAMBDA and amplitude*(B/LAMBDA)**4 <= LAMBDA
    print('all r>=4: squared amplitude', amplitude, 'times (b/lambda)^4 =', amplitude*(B/LAMBDA)**4, '<=', LAMBDA)


def finite(length):
    # Independent dynamic enumeration of an unnormalized mask distribution.
    # A fair hidden-bit descent flips with probability 23/25.
    law = {(0,0):1,(0,1):1}
    for j in range(length):
        nxt = {}
        for (mask,left), mass in law.items():
            for right in (0,1):
                flip = 23*int(left == 1 and right == 0)
                for bit, weight in ((0,25-flip),(1,flip)):
                    if weight:
                        key = mask | (bit<<j), right
                        nxt[key] = nxt.get(key,0)+mass*weight
        law = nxt
    n = 1<<length
    spec = [0]*n
    for (mask,_),v in law.items():
        assert not (mask & (mask>>1))
        spec[mask] += v
    norm = sum(spec)
    assert norm == 2*50**length
    h = moments(length)
    for i in range(length):
        for x in range(n):
            if not x>>i&1:
                y=x^(1<<i)
                spec[x],spec[y]=spec[x]+spec[y],spec[x]-spec[y]
    for mask,coeff in enumerate(spec):
        runs=[];r=0
        for i in range(length+1):
            if mask>>i&1:r+=1
            elif r:runs.append(r);r=0
        expected=Q(1)
        for r in runs:expected*=h[r]
        assert coeff == expected*norm
        # The two adjacent pairings, padded by singleton endpoints.
        groups=sum(bool(mask & (3<<j)) for j in range(length)) + (mask&1)
        assert groups == sum(r+1 for r in runs)
        assert expected**2 <= LAMBDA**groups
    return n

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--through',type=int,default=12);args=p.parse_args()
    four_point();all_lengths()
    print('direct Walsh coefficients checked:',sum(finite(j) for j in range(1,args.through+1)))
