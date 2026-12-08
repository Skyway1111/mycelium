"""Universal look-ahead certificate for distinct paired first-round prefixes."""
from itertools import permutations, combinations_with_replacement
from math import log2
import json
import numpy as np
from functools import lru_cache

def canonical(lanes, doubled, depth):
    a=tuple(sorted(lanes))
    if doubled:
        return min(a,tuple(sorted(x^((1<<depth)-1) for x in lanes)))
    return a

@lru_cache(None)
def children(g, doubled):
    counts={}
    for rel in (0,1,2,3):  # top bit of the raw triple is q
        out=set()
        for c in ((0,7) if doubled else (0,)):
            for raw in (rel,rel^7):
                # Per-lane majority(g,c,raw).
                out.add((g&c)|(g&raw)|(c&raw))
        for parity in {min(c,7^c) for c in out}:
            bucket=sorted(c for c in out if min(c,c^7)==parity)
            child=(bucket[0], len(bucket)==2)
            counts[child]=counts.get(child,0)+1
    return counts

def graph(depth):
    words=[(d,x) for d in (False,True) for x in combinations_with_replacement(range(1<<depth),3)
           if canonical(x,d,depth)==x]
    ids={s:i for i,s in enumerate(words)}
    edges=np.zeros((len(words),8,16),np.int32)
    weights=np.zeros_like(edges,dtype=np.int64)
    for i,(d,lanes) in enumerate(words):
        g=sum((v&1)<<j for j,v in enumerate(lanes))
        for u in range(8):
            for k,((c,dd),cnt) in enumerate(children(g,d).items()):
                nxt=[((v>>1)|((u>>j&1)<<(depth-1)))^(((c>>j)&1)*((1<<depth)-1)) for j,v in enumerate(lanes)]
                edges[i,u,k]=ids[dd,canonical(nxt,dd,depth)]
                weights[i,u,k]=cnt
    return words,edges,weights

def run(depth):
    states,edges,weights=graph(depth)
    f=np.full(len(states),1<<36,dtype=np.int64)
    def step(f):return (f[edges]*weights).sum(axis=2).max(axis=1)
    for i in range(200):
        g=step(f)
        f=np.rint(g.astype(float)*(2**36/int(g.max()))).astype(np.int64)
    g=step(f)
    scale=10**10
    num=max((int(x)*scale+8*int(y)-1)//(8*int(y)) for x,y in zip(g,f))
    assert all(int(x)*scale<=8*int(y)*num for x,y in zip(g,f))
    cert=dict(depth=depth,states=len(f),numerator=num,denominator=scale,delta=-log2(num/scale),weights=f.tolist())
    with open(f'merged_certificate_{depth}.json','w') as out:json.dump(cert,out)
    print({k:v for k,v in cert.items() if k!='weights'},flush=True)

if __name__=='__main__':
    import sys
    for d in map(int,sys.argv[1:] or [2,3,4]):run(d)
