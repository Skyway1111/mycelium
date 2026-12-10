"""Finite look-ahead comparison for the three carry chains, with an integer certificate."""
from itertools import product, combinations_with_replacement
from math import log2
import json
import numpy as np

def graph(depth):
    # Each lane's history is its next depth bits of G, XOR its current carry.
    # Toggling a whole lane (carry and history) is a symmetry.
    # Sorting the three lanes also quotients their permutation symmetry.
    words = list(combinations_with_replacement(range(1 << depth), 3))
    lookup = {s:i for i,s in enumerate(words)}
    edges = np.empty((len(words),8,8),dtype=np.int32)
    for i, lanes in enumerate(words):
        for extension in range(8):
            for coin in range(8):
                dst = []
                for j,lane in enumerate(lanes):
                    g = lane & 1
                    # In local coordinates current carry is zero. If g=0 it stays zero.
                    carry = g & (coin >> j)
                    new = (lane >> 1) | ((extension >> j & 1) << (depth-1))
                    dst.append(new ^ (carry * ((1 << depth)-1)))
                edges[i,extension,coin] = lookup[tuple(sorted(dst))]
    discount = np.array([1 if all(x%2==0 for x in s) else 2 for s in words],dtype=np.int64)
    return words,edges,discount

def run(depth):
    words,edges,d=graph(depth)
    f=np.full(len(words),1<<36,dtype=np.int64)
    # F(f) = max_e sum_over_coins(weight * f(next))/16; includes access to carry state.
    def step(f): return f[edges].sum(axis=2).max(axis=1)*d
    for i in range(320):
        g=step(f)
        f=np.rint(g.astype(float)*(2**36/int(g.max()))).astype(np.int64)
    g=step(f)
    # Independently check exact inequalities with integer arithmetic (the products need >64 bits).
    scale=10**10
    numerator=max((int(x)*scale+16*int(y)-1)//(16*int(y)) for x,y in zip(g,f))
    assert all(int(x)*scale<=16*int(y)*numerator for x,y in zip(g,f))
    return dict(depth=depth,states=len(f),numerator=numerator,denominator=scale,
                delta=-log2(numerator/scale),weights=f.tolist())

if __name__=='__main__':
    import sys
    results=[]
    for depth in map(int,sys.argv[1:] or [3,4,5]):
        result=run(depth)
        results.append(result)
        print({k:v for k,v in result.items() if k!='weights'},flush=True)
    with open('carry_certificate.json','w') as out: json.dump(results[-1],out)
