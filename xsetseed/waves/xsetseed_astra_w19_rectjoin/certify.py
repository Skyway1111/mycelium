"""Exact rational entropy enclosures and physical checks for the reported rates."""
from fractions import Fraction as Q
from math import factorial
from midpoint import TAU,cap_cost,constant_neighbors,boundary,normalization,shear
from markers import raw_rows
from bounds import bits,logq,outward

def h(x):
    if not x or x==1:return Q(0),Q(0)
    lo,hi=logq(x);bl,bh=logq(1-x)
    return -x*hi-(1-x)*bh,-x*lo-(1-x)*bl


def cap_saving(L):
    a,b=cap_cost(L)
    nats=-(3*a+b)/4
    assert nats>0
    return bits(nats)


def star_saving(L):
    D=2*L-1+Q(2,1<<L)
    lo,hi=logq(D)
    return (L-Q(5,2)*hi)/4,(L-Q(5,2)*lo)/4


def alternating():
    L=10;p=Q(2,1<<L);q=Q(11,1<<L);k=Q(171,250)*p;s=k/5
    sl,sh=h(s);kl,kh=h(s/k);ql,qh=logq(q)
    A=(sl-k*kh+s*(1+ql),sh-k*kl+s*(1+qh))
    B=(2*s*ql,2*s*qh)
    good=(-(3*A[1]+B[1])/4,-(3*A[0]+B[0])/4)
    lo,hi=logq(k/p);ll,lh=logq((1-k)/(1-p))
    tail=((k*lo+(1-k)*ll)/4,(k*hi+(1-k)*lh)/4)
    dl=min(good[0],tail[0])/L;dh=min(good[1],tail[1])/L
    assert dl>Q(19,10**7)
    assert sum(Q(8**i,factorial(i)) for i in range(16))>2900
    finite=137**3*(Q(1,2900)+Q(17,65536))**2
    assert finite<Q(939,1000)
    print('literal alternating cover width 8388608, objective upper',finite)
    print('alternating mean-time saving per T',outward(dl,dh,13))
    print('alternating good and tail savings per d',outward(*good,13),outward(*tail,13))


def run_rates():
    gains={}
    for L in range(7,19):
        gains[L]=cap_saving(L) if L<=11 else star_saving(L)
        print('per block',L,'midpoint' if L<=11 else 'stars',outward(*gains[L],11))
    gains[6]=(Q(0),Q(0))
    lo=hi=Q(0)
    for r in range(5,17):
        weight=2*Q(3,4)**2*(1-Q(1,4)**4)**2*Q(1,4)**(r-1)
        lo+=weight*(2*gains[r+1][0]+gains[r+2][0])/3
        hi+=weight*(2*gains[r+1][1]+gains[r+2][1])/3
    assert lo>Q(18976,10**10)
    print('iid saving per T',outward(lo,hi,15))
    print('ratio to reported 1.7775e-9',outward(lo/Q(17775,10**13),hi/Q(17775,10**13),4))


def audit():
    for L in range(2,13):
        size=1<<L
        def feature(x):
            gray=x^(x>>1);j=boundary(x,L)
            return tuple((2 if i==j else 5)*(1-2*((gray>>i)&1)) for i in range(L))
        features=list(map(feature,range(size)))
        assert all(sum(col)==0 for col in zip(*features))
        assert all(sum(a*a for a in f)==25*L-21 for f in features)
        worst=max(sum((a-b)**2 for a,b in zip(features[x],features[y]))
                  for x in range(size) for y in constant_neighbors(x,L))
        assert worst<=118
        if L>=7:assert 5*worst<4*(25*L-21)
        print('squared midpoint diameter x25',L,worst)
    for L in range(2,6):
        size=1<<L
        for s in range(size):
            for t in range(size):
                try:left,right,active=normalization(s,t,L)
                except ValueError:continue
                row=raw_rows(L,s,t)
                assert all(set(constant_neighbors(x^left,L))==
                           {shear(y^right,L,active) for y in range(size) if row[x]>>y&1}
                           for x in range(size))
    print('affine normalizations verified directly through width five')


if __name__=='__main__':
    alternating();run_rates();audit()
