"""Exact local addition relations and their affine relabelings."""
from functools import cache
from itertools import product
import numpy as np


def relation(L,s,t):
    n=1<<L; x=np.arange(n,dtype=np.int32); result=np.zeros((n,n),dtype=bool)
    for start in range(0,n,128):
        v=x[start:start+128,None]; y=v^x
        for i,j in product((0,1),repeat=2):
            result[v,((x+s+i)^(y+t+j))&(n-1)]=True
    return result


def canonical(L,s,t):
    """Return a representative, the left XOR, right XOR before shear, and shear bit."""
    n=1<<L; mask=n-1; top=n//2; q=n//4
    flip=(s^t)&1
    if s&1:s^=mask
    if t&1:t^=mask
    left=mask if flip else 0
    def norm(s,t):
        change=int(bool(s&q)); d=change*q
        # Subtract the common d. Addition/subtraction of q has the same shear,
        # and a common constant cancels between the two XOR operands.
        a,b=(s-d)%n,(t-d)%n
        return (a&(top-1),b&(top-1)),left^((a^b)&top),change
    pair,right,active=min((norm(s,t),norm(t,s)),key=lambda x:x[0])
    # The independent complements apply before the common shear on the right.
    # Canonical word = shear(original ^ left) ^ ((a^b)&top).
    return (*pair,left,right,active)


def shear(v,L,active):
    return v^(((v>>(L-2))&active)<<(L-1))


@cache
def classes(L):
    groups={}
    for s,t in product(range(1<<L),repeat=2):
        k=canonical(L,s,t)[:2]
        groups[k]=groups.get(k,0)+1
    return groups


def orbit(L,a,b):
    n=1<<L;mask=n-1;top=n//2;q=n//4;out=set()
    for x,y in ((a,b),(b,a)):
        for common in (0,q):
            for l in (0,top):
                for r in (0,top):
                    s=(x+common+l)&mask;t=(y+common+r)&mask
                    for u in (s,s^mask):
                        for v in (t,t^mask):out.add((u,v))
    assert all(canonical(L,s,t)[:2]==(a,b) for s,t in out);return sorted(out)


def digit(word,L,phase=0):
    return sum(int(word[(i+phase)%len(word)])<<i for i in range(L))


def period_keys(L):
    from math import lcm
    return sorted({canonical(L,digit(s,L,i),digit(t,L,i))[:2]
                   for s,t in [('001','010'),('0001','0010'),('01','001')]
                   for i in range(lcm(len(s),len(t)))})


if __name__=='__main__':
    from random import Random
    rng=Random(22022)
    for L in range(3,11):
        n=1<<L; words=np.arange(n)
        for _ in range(35):
            s,t=rng.randrange(n),rng.randrange(n)
            a,b,l,r,h=canonical(L,s,t)
            src=relation(L,s,t);dst=relation(L,a,b)
            assert np.array_equal(src,dst[words[:,None]^l,shear(words^r,L,h)])
        print(L,len(classes(L)),len(period_keys(L)),flush=True)
