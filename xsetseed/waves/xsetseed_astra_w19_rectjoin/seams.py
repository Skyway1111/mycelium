"""Exact totals for explicit shared carry-state postings, and the sharp prefix visibility boundary."""
from fractions import Fraction as Q
from pathlib import Path
from random import Random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'xsetseed_astra_w16_carryhulls'))
from solvers import invshift,shifts


def seam_tables(L,s,t):
    n=1<<L
    edges=[[set() for _ in range(4)] for _ in range(4)]
    for c in range(4):
        for x in range(n):
            for y in range(n):
                u=x+s+(c&1);v=y+t+(c>>1)
                e=(u>>L)|((v>>L)<<1)
                edges[c][e].add((x^y,(u^v)%n))
    A=[[len({x for x,y in h}) for h in row] for row in edges]
    B=[[len({y for x,y in h}) for h in row] for row in edges]
    E=[[len(h) for h in row] for row in edges]
    return A,B,E


def total(tables):
    x=[1]*4
    for table in tables:x=[sum(x[i]*table[i][j] for i in range(4)) for j in range(4)]
    return sum(x)


def count(L,s,t,d):
    A,B,E=seam_tables(L,s,t);n=1<<L
    al=Q(total([A,E]*(d//2)),n**d)
    ar=Q(total([E,B]*(d//2)),n**d)
    beta=Q(total([E]*d),n**(2*d))
    return al,ar,beta


def visibility():
    rng=Random(19019)
    for n in [*range(12,25),64,128,256]:
        a,b=shifts(n);g=max(1,a//4);p=n-g;ell=p-2*b
        if ell<0:continue
        N=1<<n
        for _ in range(30):
            k1,k2,w=(rng.randrange(N)|1 for _ in range(3))
            v=lambda x: (invshift(x,b,n)*pow(k1,-1,N))%N
            # Multiplying the two candidate preimages by K2 yields the same output prefix.
            assert ((w*k2)^((w^(1<<p))*k2))% (1<<p)==0
            diff=v(w)^v(w^(1<<p))
            assert (diff&-diff)==1<<ell


if __name__=='__main__':
    visibility()
    print('L,lane0,lane1,d,alpha_left,alpha_right,beta,strict')
    for L in [2,4,6,8]:
        n=1<<L;alt=(n-1)//3
        for s,t in ((0,0),(alt,alt),(0,alt)):
            for d in (2,8,16):
                a,b,area=count(L,s,t,d)
                print(L,s,t,d,a,b,area,int(a**3*b**3*area**2<1),sep=',')
