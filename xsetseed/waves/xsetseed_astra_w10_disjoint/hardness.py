"""Explicit physical sparse-OV restriction, nonlinear rank and description bounds."""
import argparse
import json
import subprocess
from itertools import product
from fractions import Fraction as F
from math import floor
from investigate import ROOT, K1, denominator, geometry, rank, unshift
from geometry import lll, inverse


def deposit(value,d): return sum(((value>>i)&1)<<(3*i) for i in range(d))


def joint(d):
    n,k,b=64*d,10*d,27*d; P=1<<n; m=1<<(n-k); j=7*d
    s=n-k-b; D=deposit((1<<d)-1,d)<<j; G=(-(D<<s))%P
    K2=1+(1<<(n-j)); I=(1<<(n-j))-1; W=2*((1<<(34*d))-1)
    assert m-3*(1<<(n-b))>W and (1<<(s+j+1))>W
    # Legal low x labels and top w contributions, both converted using the actual multiplier.
    def low(mask):
        y=mask<<s
        return (y^(y>>b))%m
    left=[low(2*deposit(x,d)<<j) for x in range(1<<d)]
    right=[low(D|(6*deposit(y,d)<<j)) for y in range(1<<d)]
    expected=bytearray(); inverse=pow(K2,-1,P)
    for x,y in product(range(1<<d),repeat=2):
        T=3*deposit(x^y,d)<<j
        # The theoretical common T is a digit in w=Jx, not the top digit of x.
        words=[K2*(lowpart+m*T)%P for lowpart in (left[x],right[y])]
        l,h=(I*unshift(inverse*v%P,b)%P for v in words)
        residual=(h-l-G)%P; ok=min(residual,-residual%P)<=W
        assert ok==(not x&y); expected.append(ok)
    for x,y in product(range(2),repeat=2):
        local=any((t^(1+6*y))-(t^(2*x))==1 for t in range(8))
        assert local==(not x&y)
    if d==1:
        raw=[n,k,I,inverse,G,len(left),*left,len(right),*right]
        actual=subprocess.run([ROOT/'.tiles','oracle'],input=' '.join(map(str,raw)).encode(),capture_output=True,check=True).stdout
        assert actual==expected
    print(json.dumps(dict(test='joint',n=n,k=k,d=d,pairs=len(expected),positive=sum(expected),raw_completion_sweep=d==1)))


def native_separation():
    n,k,b=64,10,27; P=1<<n; N=1<<k; m=P//N; B=1<<b
    W=2*((1<<34)-1); d=k//3; D=deposit((1<<d)-1,d); K2=1+(P>>1)
    def low(a): return (a<<b)^a
    L=[low(2*deposit(x,d)) for x in range(1<<d)]
    R=[low(D | (6*deposit(y,d))) for y in range(1<<d)]
    want=bytes(int(not x&y) for x,y in product(range(1<<d),repeat=2))
    for name,I in [('production',pow(K1,-1,P)),('denominator',denominator(n)[3])]:
        widths=[W,N,2*N]; rows=[[P,0,0],[I*(m+1)%P,1,0],[I*B%P,0,1]]
        red=lll([[F(v,w) for v,w in zip(row,widths)] for row in rows]); bounds=[floor(sum(map(abs,col))) for col in zip(*inverse(red))]
        for z in product(*(range(-v,v+1) for v in bounds)):
            if any(z): assert max(abs(sum(row[j]*v for row,v in zip(red,z))) for j in range(3))>1
        G=I*B*D%P
        raw=[n,k,I,K2,G,len(L),*L,len(R),*R]
        out=subprocess.run([ROOT/'.tiles','oracle'],input=' '.join(map(str,raw)).encode(),capture_output=True,check=True).stdout
        assert out==want
        for x,y in product(range(1<<d),repeat=2):
            T=3*deposit(x^y,d); words=[K2*(w+m*T)%P for w in (L[x],R[y])]
            l,h=[I*unshift(K2*v%P,b)%P for v in words]; e=(h-l-G)%P
            assert (min(e,-e%P)<=W)==(not x&y)
        print(json.dumps(dict(test='native_separation',family=name,n=n,k=k,d=d,ell=str(geometry(n,k,I)[3]),bounds=bounds,pairs=len(out),positive=sum(out))))


def carry_rank(t):
    n,k=64*t,10*t; b=27*t; m=1<<(n-k); P=1<<n; J=3+m
    g=k//3; gaps=[(10*t,27*t),(37*t,54*t)]
    slots=[j for start,end in gaps for j in range(start,end-6,7)][:g]
    assert len(slots)==g
    clear=(m-1)&~(((1<<k)-1)<<(27*t))&~((1<<k)-1)
    raw=[0,2,9,2^9,21,21^2,21^9,2^9^21]
    local=[3*x for x in raw]; assert rank(local)==7
    vals=[unshift(((x<<j)*J)%m,b)&clear for j in slots for x in raw[1:]]
    assert rank(vals)==7*g
    print(json.dumps(dict(test='carry_rank',n=n,k=k,blocks=g,raw_bits=n-k,cleared_bits=clear.bit_count(),certified_rank=rank(vals),local=local)))


def capacity(n,k):
    N=1<<k; d=2*k+1
    bits=[2*(n-k)*(k+1)+3*n,2*n*(2*k+1)+3*n]
    print(json.dumps(dict(test='capacity',n=n,k=k,d=d,N=N,description_bits=bits,
                  deficit=[N*(d-k)-b-d*k for b in bits])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--gate',action='store_true'); args=parser.parse_args()
    for d in ([1] if args.gate else [1,2,3,4,6,8]): joint(d)
    native_separation()
    for t in ([1] if args.gate else [1,2,3,6,12]): carry_rank(t)
    for k in [9,10,11]: capacity(64,k)
