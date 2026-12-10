"""Exact fixed-dimensional weighted LLL certificates and native filter cardinalities."""
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent
K1 = 0xbf58476d1ce4e5b9


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def gs(basis):
    orth, mu = [], []
    for row in basis:
        v = list(row)
        m = []
        for o in orth:
            s = F(dot(row, o), dot(o, o))
            m.append(s)
            v = [x-s*y for x, y in zip(v, o)]
        orth.append(v)
        mu.append(m)
    return mu, [dot(o, o) for o in orth]


def lll(rows):
    rows = [list(row) for row in rows]
    k = 1
    while k < len(rows):
        for j in reversed(range(k)):
            mu, _ = gs(rows)
            t = math.floor(mu[k][j]+F(1, 2))
            rows[k] = [x-t*y for x, y in zip(rows[k], rows[j])]
        mu, ns = gs(rows)
        if ns[k] >= (F(3, 4)-mu[k][k-1]**2)*ns[k-1]:
            k += 1
        else:
            rows[k], rows[k-1] = rows[k-1], rows[k]
            k = max(1, k-1)
    mu, ns = gs(rows)
    assert all(abs(v) <= F(1, 2) for row in mu for v in row)
    assert all(ns[i] >= (F(3, 4)-mu[i][i-1]**2)*ns[i-1] for i in range(1, len(ns)))
    return rows


def det(rows):
    if len(rows) == 1:
        return rows[0][0]
    return sum((-1)**i*x*det([r[:i]+r[i+1:] for r in rows[1:]]) for i, x in enumerate(rows[0]))


def certificate(n,k,cleared=False):
    a,b = (30*n+32)//64, (27*n+32)//64
    m = 1 << (n-k)
    W = 2*((1 << (n-a))-1)
    windows = [(max(0,n-k-j), n-j-max(0,n-k-j)) for j in range(b,n,b)]
    c = [(pow(K1,-1,m) << s) % m for s,l in windows]
    # Zero-high canonical anchors have signed errors on each branch.
    D = [(1 if cleared else 2)*((1<<l)-1) for _,l in windows]
    weights = [W,*D]
    basis = [[1,*c]] + [[0,*[m*(i==j) for j in range(len(c))]] for i in range(len(c))]
    reduced = lll([[x*d for x,d in zip(row,weights)] for row in basis])
    rows = [[x//d for x,d in zip(row,weights)] for row in reduced]
    rows = [[-x for x in row] if row[0]<0 else row for row in rows]
    assert abs(det(rows)) == m**len(c)
    assert all((row[0]*cc-rr)%m==0 for row in rows for cc,rr in zip(c,row[1:]))
    radii = [dot(list(map(abs,row)),weights) for row in rows]
    return dict(n=n,k=k,modulus=m,window=windows,weights=weights,basis=rows,radii=radii)


def intervals(q,r,m):
    if 2*r >= m or q==0:
        yield 0,m-1
        return
    for j in range(q+1):
        lo,hi=max(0,(j*m-r+q-1)//q),min(m-1,(j*m+r)//q)
        if lo<=hi:
            yield lo,hi


def count(c, radius_factor=1):
    m = c['modulus']
    its = [iter(intervals(row[0],r*radius_factor,m)) for row,r in zip(c['basis'],c['radii'])]
    cur = [next(it) for it in its]
    total=0
    while True:
        lo=max(t[0] for t in cur)
        hi=min(t[1] for t in cur)
        total += max(0,hi-lo+1)
        i=next(i for i,t in enumerate(cur) if t[1]==hi)
        try:
            cur[i]=next(its[i])
        except StopIteration:
            return total


if __name__ == '__main__':
    cases = [(n,k) for n in (12,16,20,24,28,64) for k in (range(1,min(n//4,10)+1))]
    cases += [(n,(30*n+32)//64//4) for n in (96,128,192,256,384,512)]
    certs = [certificate(n,k) for n,k in cases]
    (ROOT/'certificates.json').write_text(json.dumps(certs,indent=1)+'\n')
    with (ROOT/'phases.txt').open('w') as f:
        for c in certs:
            if c['n']<=64:
                assert len(c['basis'])==3
                print(c['n'],c['k'],*[x for row,r in zip(c['basis'],c['radii']) for x in (row[0], min(r,c['modulus']//2))],file=f)
    clear_certs = [certificate(n,k,True) for n,k in cases]
    (ROOT/'clear_certificates.json').write_text(json.dumps(clear_certs,indent=1)+'\n')
    with (ROOT/'clear_phases.txt').open('w') as f:
        for c in clear_certs:
            if c['n']<=64:
                print(c['n'],c['k'],*[x for row,r in zip(c['basis'],c['radii']) for x in (row[0],min(r,c['modulus']//2))],file=f)
    native=[]
    for c in certs:
        if c['n']==64 and 4<=c['k']<=10:
            s=count(c)
            k=c['k']; m=c['modulus']
            native.append(dict(**c,passing_residues=s,expected_leaves=s*(1<<k),anchors=2*m,anchor_plus_leaves=2*m+s*(1<<k)))
    (ROOT/'native.json').write_text(json.dumps(native,indent=1)+'\n')

