"""Exact Walsh and limiting tilted spectra for independent binary quadratic measurements."""
from collections import Counter
from fractions import Fraction as F
from functools import cache
from math import comb, prod
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xsetseed_astra_w16_extremal"))
from spectrum import P, add, bracket, mul


def walsh(a):
    v = a.copy()
    k = 1
    while k < len(v):
        b = v.reshape(-1, 2 * k)
        x, y = b[:, :k].copy(), b[:, k:].copy()
        b[:, :k], b[:, k:] = x + y, x - y
        k *= 2
    return v


def tests(s, degrees):
    # Nested order: the coefficients on the first d variables form a prefix.
    return [
        (j, (1 << i) | t)
        for i in range(s)
        for j, degree in enumerate(degrees)
        for t in ([0] if degree == 1 else [0] + [1 << a for a in range(i)])
    ]


@cache
def observed(s, degrees):
    # Bit k records that some nonzero input has joint label k.
    terms = tests(s, degrees)
    ids = np.arange(1 << len(terms), dtype=np.uint32)
    seen = np.zeros(len(ids), dtype=np.uint16)
    for v in range(1, 1 << s):
        label = np.zeros(len(ids), dtype=np.uint8)
        for j in range(len(degrees)):
            for k, (who, monomial) in enumerate(terms):
                if who == j and v & monomial == monomial:
                    label ^= (((ids >> k) & 1) << j).astype(np.uint8)
        seen |= 1 << label.astype(np.uint16)
    return seen


def distribution(s, degrees, forbidden):
    spec = walsh(((observed(s, degrees) & forbidden) == 0).astype(np.int64))
    assert int(spec[0]) * len(spec) == sqsum(spec, spec)
    return spec


def choose2(d, e):
    return prod(2**d - 2**i for i in range(e)) // prod(2**e - 2**i for i in range(e))


def sqsum(x, y):
    # Split large inner products before summing with Python integers.
    if max(abs(int(x.min())), abs(int(x.max()))) * max(abs(int(y.min())), abs(int(y.max()))) * len(x) < 2**63:
        return int(x @ y)
    return sum(int(a) * int(b) for a, b in zip(x, y))


def tilt(degrees, forbidden=1):
    assert forbidden & 1
    top = sum(degrees)
    spectra = [distribution(s, degrees, forbidden) for s in range(top + 1)]

    @cache
    def gram(d, a, b):
        size = len(spectra[d])
        all_terms = F(sqsum(spectra[a][:size], spectra[b][:size]), len(spectra[a]) * len(spectra[b]))
        return all_terms - sum(choose2(d, e) * gram(e, a, b) for e in range(d))

    ans = []
    for parity in range(2):
        terms = Counter()
        for d in range(top + 1):
            # L_{k,e}(h)/O is a polynomial in 2^{-k}, linear in h(s-d).
            polys = [[] for a in range(top + 1)]
            basis = [F(1)]
            for i in range(top - d + 1):
                f = F((-1)**i, 2**comb(i, 2)) / P(i)
                for z in range((parity - d - i) % 2, top - d - i + 1, 2):
                    a = d + i + z
                    coeff = f / (2**comb(z, 2) * P(z))
                    polys[a] = add(polys[a], [v * coeff for v in basis])
                basis = mul(basis, [1, -(2**i)])
            multiplier = F(2**comb(d + 1, 2), prod(2**d - 2**i for i in range(d)))
            for a in range(d, top + 1):
                for b in range(d, top + 1):
                    if not polys[a] or not polys[b]:
                        continue
                    weight = multiplier * gram(d, a, b)
                    for i, coeff in enumerate(mul(polys[a], polys[b])):
                        terms[d, i] += weight * coeff
        ans.append(terms)
    return ans


def finite(t,degrees,T):
    terms=tests(t,degrees)
    alt=[(i,j) for i in range(t) for j in range(i)]
    count=1<<len(terms)
    inputs=np.arange(count,dtype=np.uint32)
    def evaluation(j,v):
        return sum(1<<k for k,(who,m) in enumerate(terms) if who==j and m&v==m)
    def parity(v):
        z=inputs & v
        for n in (16,8,4,2,1):
            z=z^(z>>n)
        return z&1
    labels=[sum(parity(evaluation(j,v))<<j for j in range(len(degrees))) for v in range(1<<t)]
    actual=[]
    predicted=[]
    for b in range(1<<len(alt)):
        kernel=[]
        for v in range(1<<t):
            y=0
            for k,(i,j) in enumerate(alt):
                if b>>k&1:y^=((v>>i&1)<<j)^((v>>j&1)<<i)
            if not y:kernel.append(v)
        basis=[];space={0}
        for v in kernel:
            if v not in space:
                basis.append(v)
                space.update([u^v for u in space])
        live=np.ones(count,dtype=bool)
        for v in kernel[1:]:live&=((T>>labels[v])&1)==0
        actual.extend(live)
        dualmap=[0]
        for j,m in tests(len(basis),degrees):
            vs=[v for i,v in enumerate(basis) if m>>i&1]
            x=evaluation(j,vs[0])
            if len(vs)==2:x^=evaluation(j,vs[1])^evaluation(j,vs[0]^vs[1])
            dualmap += [u^x for u in dualmap]
        p=np.zeros(count,dtype=np.int64)
        p[dualmap]=distribution(len(basis),degrees,T)*(count//len(dualmap))
        assert len(set(dualmap))==len(dualmap)
        predicted.append(p)
    predicted=np.array(predicted)
    predicted=np.stack([walsh(c) for c in predicted.T],axis=1)
    assert np.array_equal(predicted.ravel(),walsh(np.array(actual,dtype=np.int64)))
    return len(actual)


def show():
    print('independent finite coefficients:',sum(finite(3,degrees,T) for degrees,T in
          [((2,),1),((1,2),3),((2,2),1),((1,1,2),17)]))
    bound=F(14746612,10**7)
    for degrees in [(1,1),(2,),(1,2),(2,2),(1,1,2)]:
        n=0
        candidates=[]
        best=None
        for forbidden in range(1,1<<(1<<len(degrees)),2):
            for e,terms in enumerate(tilt(degrees,forbidden)):
                n+=1
                lo,hi=bracket(terms,bound)
                if hi>=1:
                    candidates.append((forbidden,e))
                if best is None or lo>best[0]:
                    best=(lo,forbidden,e)
            if forbidden==1:
                row=[]
                for terms in tilt(degrees,1):
                    a,b=F(1),F(19,10)
                    for _ in range(31):
                        m=(a+b)/2
                        lo,hi=bracket(terms,m)
                        if lo>1:b=m
                        else:
                            assert hi<1
                            a=m
                    interval=(int(10**7*a),int(10**7*b)+1)
                    row.append(interval)
                print('common-zero root brackets, units 1e-7:', degrees,row,flush=True)
        tie=1 if degrees==(1,1) else 17 if degrees==(1,1,2) else None
        assert candidates==([] if tie is None else [(tie,0),(tie,1)])
        print('masks/parities, at benchmark:',degrees,n,candidates,'largest',best[1:],flush=True)


if __name__=="__main__":
    show()
