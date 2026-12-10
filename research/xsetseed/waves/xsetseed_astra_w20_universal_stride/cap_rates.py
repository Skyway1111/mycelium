"""Finite sign moments and exact product-tilt costs for the attenuated Gray midpoint."""
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from math import comb,log2
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w19_rectjoin'))
from midpoint import boundary,constant_neighbors
from bounds import logq,outward

@cache
def histograms(L):
    N=1<<L
    vec=[tuple((2 if i==boundary(x,L) else 5)*(1-2*((x^(x>>1))>>i&1)) for i in range(L)) for x in range(N)]
    weights=set()
    for x in range(N):
        for y in constant_neighbors(x,L):
            v,w=vec[x],vec[y]; mult=tuple(sorted(Counter(abs(i+j) for i,j in zip(v,w)).items()));den=sum(i*(i+j) for i,j in zip(v,w));weights.add((mult,den))
    # Classify center Z by the histogram of scores over one uniform block.
    signatures=Counter()
    for z in range(N):
        scores=Counter()
        for x in range(N):
            v=(x^(x>>1))^z;s=5*(L-2*v.bit_count())-3*(1-2*((v>>boundary(x,L))&1));scores[s]+=1
        signatures[tuple(sorted(scores.items()))]+=1
    return weights,signatures

def probe(L):
    from math import exp,log
    shapes,signatures=histograms(L);N=1<<L
    grid=[(1+i/200) for i in range(1,101)]
    moments=[]
    for R in grid:
        v=[(cnt,sum(val*R**w for w,val in sig)/N) for sig,cnt in signatures.items()]
        moments.append((log2(R),log2(sum(c*x for c,x in v)/N),log2(sum(c*x*x for c,x in v)/N)))
    best=(0,0,0,0)
    for i in range(1,L*100):
        tau=i/20;h=0
        for shape,den in shapes:
            if any(tau*j>=den for j,c in shape):h=1000;break
            h=max(h,sum(c*((1+m)*log2(1+m)+(1-m)*log2(1-m))/2 for j,c in shape for m in [tau*j/den]))
        u1,idx=max((tau*r-a,k) for k,(r,a,b) in enumerate(moments));u2,jdx=max((2*tau*r-b,k) for k,(r,a,b) in enumerate(moments))
        d=(3*u1+u2)/4-h
        if d>best[0]:best=(d,i,idx+1,jdx+1)
    return best

# Threshold in integer sign-score units = i/20, Markov base R=1+j/200.
PARAMS={7:(161,11),8:(344,22),9:(482,29),10:(603,34),11:(725,39),12:(831,42)}

@cache
def certified(L):
    shapes,signatures=histograms(L);N=1<<L;i,j=PARAMS[L];tau=Q(i,20);R=1+Q(j,200)
    dist={a:R**a for a in range(-5*L,5*L+1)}
    values=[(num,sum(c*dist[x] for x,c in sig)/N) for sig,num in signatures.items()]
    M1=sum(num*x for num,x in values)/N;M2=sum(num*x*x for num,x in values)/N
    lr=logq(R);l1=logq(M1);l2=logq(M2)
    u=(tau*lr[0]-l1[1],tau*lr[1]-l1[0]);v=(2*tau*lr[0]-l2[1],2*tau*lr[1]-l2[0]);hs=[]
    for shape,den in shapes:
        low=high=Q(0)
        for a,count in shape:
            m=tau*a/den;assert 0<=m<1
            for coeff in (1+m,1-m):
                ql,qh=logq(coeff);low+=count*coeff*ql/2;high+=count*coeff*qh/2
        hs.append((low,high))
    h=(max(x for x,y in hs),max(y for x,y in hs));gain=((3*u[0]+v[0])/4-h[1],(3*u[1]+v[1])/4-h[0]);assert gain[0]>0
    return gain,h[1]-u[0],h[1]-v[0]

if __name__=='__main__':
    import sys
    for L in PARAMS:
        if '--probe' in sys.argv:print(L,probe(L),flush=True)
        else:print(L,PARAMS[L],outward(*certified(L)[0],13),flush=True)
