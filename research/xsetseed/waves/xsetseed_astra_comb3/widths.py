"""Exact digit-cut dimensions via gaps in a rational rotation; no 64-bit table."""
from collections import Counter
from functools import cache
from math import ceil
import json
import random
import sys

K1 = 0xBF58476D1CE4E5B9
K2 = 0x94D049BB133111EB
G = 0x9E3779B97F4A7C15


def floors(n, m, a, b):
    total = 0
    while True:
        q, a = divmod(a, m)
        total += q*n*(n-1)//2
        q, b = divmod(b, m)
        total += q*n
        if a*n+b < m:
            return total
        n, b = divmod(a*n+b, m)
        a, m = m, a


def first_distance(N, A, K):
    # Count residues <= h among j=1..A-1, then binary-search the least.
    def below(h):
        return (A-1) - (floors(A-1,N,K,K+N-1-h)-floors(A-1,N,K,K))
    lo, hi = 1, N-1
    while lo < hi:
        mid = (lo+hi)//2
        if below(mid): hi = mid
        else: lo = mid+1
    return lo


@cache
def intervals(n,k,K):
    N, A = 1<<n, 1<<k
    K %= N
    if A==1:
        return [(0,1,0,N)]
    f = first_distance(N,A,K)
    g = first_distance(N,A,N-K)
    inv = pow(K,-1,N)
    r, s = f*inv%N, -g*inv%N
    assert 1<=r<A and 1<=s<A and r+s>=A and r*g+s*f==N
    pieces=[(0,A-r,r,f),(A-r,s,r-s,f+g),(s,A,-s,g)]
    assert sum((hi-lo)*gap for lo,hi,j,gap in pieces)==N
    images=sorted((lo+j,hi+j) for lo,hi,j,gap in pieces if hi>lo)
    assert images[0][0]==0 and images[-1][1]==A and all(x[1]==y[0] for x,y in zip(images,images[1:]))
    return [p for p in pieces if p[1]>p[0]]


def within(K,L,lo,hi,gap):
    if gap>=L:
        return 0
    b=K*lo
    return hi-lo - floors(hi-lo,L,K,b+gap)+floors(hi-lo,L,K,b)


def width(n,k,K):
    if k>=n: return 1
    A=1<<k
    return A-sum(within(K,A,lo,hi,g) for lo,hi,j,g in intervals(n,k,K))


def histogram(n,k,K):
    A=1<<k
    parts=intervals(n,k,K)
    powers=[(0,A,0,0)]
    moments=[A]
    while moments[-1]:
        nxt=[]
        for lo,hi,j,z in powers:
            for l,h,d,g in parts:
                a,b=max(lo,l-j),min(hi,h-j)
                if a<b and z+g<A:
                    nxt.append((a,b,j+d,z+g))
        moments.append(sum(within(K,A,lo,hi,g) for lo,hi,j,g in nxt))
        powers=nxt
    moments.append(0)
    return {t:moments[t-1]-2*moments[t]+moments[t+1] for t in range(1,len(moments)-1)
            if moments[t-1]-2*moments[t]+moments[t+1]}


def relrank(hist,err=0.1):
    # Exact squared-error-budget convention, err=1/10.
    total=sum(m*d for m,d in hist.items())
    needed=(99*total+99)//100
    used=0
    for mult, dim in sorted(hist.items(),reverse=True):
        pick=min(dim,(needed+mult-1)//mult)
        used+=pick
        needed-=pick*mult
        if needed<=0:return used


def verify():
    rand=random.Random(238924)
    for n in range(2,12):
        for k in range(1,n):
            for K in [1,(1<<n)-1,K1,K2,rand.randrange(1,1<<n,2)]:
                raw=Counter((K*i% (1<<n))>>k for i in range(1<<k))
                assert width(n,k,K)==len(raw)
                if k<=n//2+1:
                    assert histogram(n,k,K)==Counter(raw.values())
    print("all brute-force width and multiplicity checks passed",file=sys.stderr)


def main():
    verify()
    results=[]
    for n in [12,16,20,24,32,64]:
        for name,K0 in [('K1',K1),('K2',K2),('K1inv',pow(K1,-1,1<<n)),('K2inv',pow(K2,-1,1<<n))]:
            K=K0% (1<<n)
            k=n//2
            prof=[width(n,i,K) for i in range(n+1)]
            hist=histogram(n,k,K)
            pair=Counter()
            for a,da in hist.items():
                for b,db in hist.items():
                    pair[a*b]+=da*db
            assert sum(hist.values())==prof[k]
            results.append(dict(n=n,K=name,balanced=prof[k],peak=max(prof),peak_cut=prof.index(max(prof)),
                                profile=prof,top_character=width(n-1,k,K),bucket_multiplicities=hist,
                                graph_r10=relrank(hist),two_graph_r10=relrank(pair)))
    print(json.dumps(results,indent=1))
if __name__=='__main__':main()
