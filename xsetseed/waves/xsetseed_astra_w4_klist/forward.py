"""Check the exact physical Cayley language and the elementary biclique certificates."""
from itertools import combinations
import json
import random


def fib(n):
    a,b=0,1
    for _ in range(n):
        a,b=b,a+b
    return a


def allowed(d,r):
    z=((1<<r)-1)^d
    return bool(d&1) and not (z&(z>>1))


def audit(n):
    a,b=(30*n+32)//64,(27*n+32)//64
    r=min(a,n-a)
    h=sum(1<<i for i in range(0,r,2))
    mask=(1<<r)-1
    totalmask=(1<<n)-1
    stride=h<<a
    rng=random.Random(443+n)
    if r<=16:
        differences={y ^ ((y+h)&mask) for y in range(1<<r)}
        assert differences=={d for d in range(1<<r) if allowed(d,r)}
        assert len(differences)==fib(r+1)
    for _ in range(4096):
        y,x=rng.getrandbits(r),rng.getrandbits(r)
        raw=(y<<a)|(x^y)
        other=(raw+stride)&totalmask
        left=(raw^(raw>>a))&mask
        right=(other^(other>>a))&mask
        assert left==x and left^right==y^((y+h)&mask) and allowed(left^right,r)
    assert all(allowed(mask^(1<<i),r) for i in range(1,r))
    # The converse builds a raw Y for each accepted d by choosing the required carry.
    for _ in range(4096):
        d=1
        for i in range(1,r):
            d|=(rng.getrandbits(1) if d>>(i-1)&1 else 1)<<i
        y=0
        for i in range(r-1):
            if d>>i&1:
                y|=(((d^h)>>(i+1))&1)<<i
        assert y^((y+h)&mask)==d
    return dict(n=n,r=r,accepted_differences=fib(r+1),full_difference_enumeration=r<=16,
                common_components=2,raw_witness_samples=4096,converse_samples=4096,
                live_inverse_r=max(0,n-2*b-a//4))


if __name__=='__main__':
    rects=[(s,t) for s in range(1,16) for t in range(1,16) if not s&t]
    assert max(s.bit_count()*t.bit_count() for s,t in rects)==4
    balanced=[(s,t) for s,t in rects if s.bit_count()==t.bit_count()==2]
    assert len(balanced)==6
    for x,y in combinations(range(4),2):
        assert sum((s>>x)&(t>>y)&1 for s,t in balanced)==2
    for n in [*range(12,29),64]:
        print(json.dumps(audit(n)))
