"""Block Bellman certificate with stride digits fixed throughout each block."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import json


def next_state(st,g,h):
    out=[0]*4
    for c,d,x,y in product(range(2),repeat=4):
        if st & (1<<(2*c+d)):
            v=x^y
            out[v+2*(v^g^h^c^d)] |= 1<<(2*((x+g+c)//2)+(y+h+d)//2)
    return out


T=[[[*next_state(st,g,h)] for st in range(16)] for g,h in product(range(2),repeat=2)]
def product_step(v,M):
    return tuple(v[a]+v[b]+v[c]+v[d] for a,b,c,d in M)
def dominates(v,w):
    return all(x>=y for x,y in zip(v,w))
def apply(v,depth):
    vectors={tuple(v)}
    for _ in range(depth):
        new={product_step(w,M) for w in vectors for M in T}
        keep=[]
        for w in sorted(new,key=sum,reverse=True):
            if not any(dominates(x,w) for x in keep):
                keep.append(w)
        vectors=keep
    return [max(z) for z in zip(*vectors)]


if __name__=='__main__':
    import argparse, math
    parser=argparse.ArgumentParser()
    parser.add_argument('length',type=int,nargs='?',default=4)
    k=parser.parse_args().length
    v=[0]+[1]*15
    for j in range(9): v=apply(v,k)
    w=apply(v,k)
    r=max(Fraction(b,a) for a,b in zip(v[1:],w[1:]))
    beta=math.log2(r)/k
    print(json.dumps(dict(length=k,weights=v,images=w,num=r.numerator,den=r.denominator,
                          log_per_b=beta,d=2-beta),indent=1))
