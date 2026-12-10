"""Tensor certificates for the full three-window relation on lifted denominator lines."""
from itertools import product
from math import gcd,isqrt
from coset import constant_pair
import json

EDGE=[(i,b) for i in range(3) for b in range(8) if b>>i&1==0]
POINT=[{b,b|(1<<i)} for i,b in EDGE]
ADJ=[sum(1<<j for j,y in enumerate(POINT) if x&y) for x in POINT]


def maximal_rectangle():
    best=0
    for mask in range(1,1<<12):
        common=(1<<12)-1
        for i,row in enumerate(ADJ):
            if mask>>i&1:
                common &= row
        best=max(best,mask.bit_count()*common.bit_count())
        left=[i for i in range(12) if mask>>i&1]
        right=[j for j in range(12) if common>>j&1]
        if min(len(left),len(right))<=1 or max(len(left),len(right))<=2:
            continue
        # Every remaining nonempty rectangle sits inside the three-edge star at one vertex.
        assert set.intersection(*(POINT[i] for i in left+right))
    assert best==9 and sum(row.bit_count() for row in ADJ)==60
    return best


def invertible(p1,p2,r1,r2,lifted,q,h,d):
    a=(p1+p2)%q
    if not a or (1<<h)>=q//2:
        return False
    ratio=-(p1-p2)*pow(a,-1,q)%q
    coeff=(r1+r2+lifted,r1+r2-lifted,r1-r2+lifted)
    for i,j in product(range(1-(1<<d),1<<d),repeat=2):
        if not i and not j:
            continue
        x=ratio*(i-j)%q
        if x>q//2:
            x-=q
        if abs(x)<(1<<h) and (coeff[0]*x+coeff[1]*i+coeff[2]*j)%(1<<h)==0:
            return False
    return True


def select(n,k,d,q):
    a,b=(30*n+32)//64,(27*n+32)//64
    h,B=min(n-2*b,k),1<<b
    for r1 in range(1,isqrt(q)+1,2):
        for r2 in range(2,isqrt(q)+1,2):
            if gcd(r1,r2)>1:
                continue
            base=pow(q,-1,B*B)*(B*r2+r1)%(B*B)
            p2=(q*base-B*r2-r1)//(B*B)
            p1=B*p2+r2
            if constant_pair(p1,p2,q,a//4):
                continue
            for t in range(1<<h):
                lifted=p2+q*t
                if invertible(p1,p2,r1,r2,lifted,q,h,d):
                    return r1,r2,base+t*B*B,lifted
    raise ValueError('No line')


def parameters(word):
    fixed=[0,0,0]
    masks=[0,0]
    for j,s in enumerate(word):
        axis,bits=EDGE[s]
        for i in range(3):
            fixed[i]+=((bits>>i)&1)<<j
        if axis:
            masks[2-axis]|=1<<j
    o,p,r=fixed
    return o+p+r,o+p-r-masks[0],o-p+r-masks[1],*masks


def sample(n,k,d,q):
    r1,r2,I,p2=select(n,k,d,q)
    a,b=(30*n+32)//64,(27*n+32)//64
    h=min(k,n-2*b)
    c=k-h
    B=1<<b
    p1=B*p2+r2
    assert q*I==B*B*p2+B*r2+r1
    size=q<<k
    weights=(1<<(n-k),1<<(n-k-b),1<<max(0,n-k-2*b))
    def scalar(t,x,y):
        return (q*I*t+p1*x+(p2*y<<c))%size
    def physical(t,x,y):
        return I*(weights[0]*t+weights[1]*x+weights[2]*y)%(1<<n)
    full=set()
    physical_res=[]
    for u,o,p,r in product(range(1<<c),range(1<<h),range(1<<d),range(1<<d)):
        coord=(u+((o+p+r)<<c),u+((o+p-r)<<c),o-p+r)
        full.add(scalar(*coord))
        physical_res.append(physical(*coord))
    assert len(full)==(1<<(k+2*d))
    physical_res.sort()
    spacing=min(physical_res[0]+(1<<n)-physical_res[-1],
                min(y-x for x,y in zip(physical_res,physical_res[1:])))
    width=2*((1<<(n-a))-1)
    assert spacing>width
    # Exhaust the 12x12 relation, then exercise repeated independent digits.
    symbols=list(range(12))
    words=list(product(symbols,repeat=1))
    if d>1:
        from random import Random
        rng=Random(777+n+k)
        words += [tuple(rng.choices(symbols,k=d)) for _ in range(64)]
    sets=[]
    for w in words:
        dt,dx,dy,m1,m2=parameters(w)
        sets.append({scalar(t+(dt<<c),(t^(m1<<c))+(dx<<c),((t>>c)^m2)+dy) for t in range(1<<k)})
    for i,l in enumerate(words):
        for j,r in enumerate(words):
            if len(l)==len(r):
                assert bool(sets[i]&sets[j])==all(ADJ[x]>>y&1 for x,y in zip(l,r))
    print(json.dumps(dict(n=n,k=k,h=h,d=d,Q=q,r1=r1,r2=r2,I=I,
                          injective=len(full),min_word_gap=spacing,W=width)),flush=True)

if __name__=='__main__':
    print(json.dumps(dict(rectangle_max=maximal_rectangle(),local_edges=sum(row.bit_count() for row in ADJ))))
    for case in [(48,6,3,509),(64,9,4,8191),(64,11,4,8191)]:
        sample(*case)
