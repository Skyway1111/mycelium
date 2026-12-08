"""Finite certificates for the line construction. All decisions use integers."""
from fractions import Fraction
from math import comb, gcd, isqrt
from random import Random
import json
import numpy as np

def certificate(n,Q):
    assert all(Q%i for i in range(2,isqrt(Q)+1))
    a,b=(30*n+32)//64,(27*n+32)//64
    k=a//4
    B,m,W=1<<b,1<<(n-k),2*((1<<(n-a))-1)
    rand=Random(n)
    radius=min(isqrt(Q),max(1,Q//(8*(1<<(a-b)))))
    pairs={(1,1)}
    for _ in range(60):
        x=2*rand.randrange((radius+1)//2)+1
        y=rand.randrange(1,radius+1)
        if gcd(x,y)==1:pairs.add((x,y))
        if len(pairs)>=12:break
    prefix=[((1<<k)*x)//Q for x in range(Q)]
    jumps=[(x^(x>>1))&((1<<(k-1))-1) for x in prefix]
    best=None
    for u,v in sorted(pairs):
        lo=pow(Q,-1,B)*u%B
        p1=(Q*lo-u)//B
        hi=pow(Q,-1,B)*(v-p1)%B
        I=lo+B*hi
        p2=(Q*I-B*v-u)//(B*B)
        assert Q*lo==B*p1+u and Q*I==B*B*p2+B*v+u and I%2
        A,C=(p1+p2)%Q,(p1-p2)%Q
        if not A or not C:continue
        ratio=C*pow(A,-1,Q)%Q
        minimum=min((jumps[h]|jumps[h*ratio%Q]).bit_count() for h in range(1,Q))
        row=(minimum,-(u+v),u,v,I,p1,p2)
        if best is None or row>best:best=row
    minimum,_,u,v,I,p1,p2=best
    eps=Fraction((u+v)*B+u,Q*B*B)
    eta=Fraction(m*(1<<k),W)*eps
    assert eta<Fraction(1,8)
    # Every useful q has q W / m < 1/2. At any bit the perturbation is <= eta/4.
    threshold=Fraction(1,4)-eta/4
    needed=-(-threshold.denominator//threshold.numerator)
    bad=Fraction(sum(comb(minimum,j) for j in range(min(minimum,needed-1)+1)),1<<minimum)
    H=B>>k
    rad=Fraction(Q*W,4*m)
    lower=min(Fraction(1),Fraction((2*rad*H).__floor__(),H))
    residues=np.arange(1,Q,dtype=np.int64)
    plus=residues*(p1%Q+p2%Q)%Q
    minus=residues*(p1%Q-p2%Q)%Q
    min_sum=np.zeros_like(residues)
    for _ in range(k):
        min_sum+=np.minimum(np.minimum(plus,Q-plus),np.minimum(minus,Q-minus))
        plus=2*plus%Q
        minus=2*minus%Q
    return dict(n=n,k=k,Q=Q,r1=u,r2=v,I=I,p1=p1,p2=p2,
                minimum_transition_positions=minimum,eta=str(eta),
                chosen_positions_to_saturate=needed,single_axis_exception_upper=str(bad),
                grid_target_lower=str(lower),nonzero_line_points_checked=Q-1,
                min_width_numerator=int(min_sum.min()),width_denominator=Q,
                nonresonant_classes_possibly_informative=int(np.count_nonzero(2*min_sum<Q)))

if __name__=='__main__':
    for n,Q in [(64,193),(96,1009),(128,8191),(160,32749),(192,65521),(224,262139)]:
        print(json.dumps(certificate(n,Q)),flush=True)
