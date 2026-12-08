"""Integer look-ahead bounds for two- and three-lane distinct carry labels."""
from functools import cache
from itertools import combinations_with_replacement
import numpy as np


def graph(lanes,depth):
    full = (1 << lanes)-1
    mask = (1 << depth)-1
    def canon(word,pair):
        t = tuple(sorted(word))
        return min(t,tuple(sorted(i^mask for i in t))) if pair else t
    states = [(d,w) for d in (False,True)
              for w in combinations_with_replacement(range(mask+1),lanes) if canon(w,d)==w]
    ids = {w:j for j,w in enumerate(states)}
    @cache
    def successors(stride,pair):
        result = {}
        for first in range(1 << (lanes-1)):
            exits = {(stride&c)|(stride&x)|(c&x)
                     for c in ((0,full) if pair else (0,)) for x in (first,first^full)}
            for representative in {min(c,full^c) for c in exits}:
                both = representative in exits and (full^representative) in exits
                c = representative if representative in exits else full^representative
                result[c,both] = result.get((c,both),0)+1
        return result
    edges = np.zeros((len(states),full+1,full+1),np.int32)
    mult = np.zeros_like(edges,dtype=np.int8)
    for i,(pair,word) in enumerate(states):
        stride = sum((w&1) << j for j,w in enumerate(word))
        for g in range(full+1):
            shifted = [(w >> 1)|((g >> j & 1) << (depth-1)) for j,w in enumerate(word)]
            for k,((c,cd),cnt) in enumerate(successors(stride,pair).items()):
                nxt = [w^((c >> j & 1)*mask) for j,w in enumerate(shifted)]
                edges[i,g,k] = ids[cd,canon(nxt,cd)]
                mult[i,g,k] = cnt
    return edges,mult


def certify(lanes,depth,steps=130):
    from fractions import Fraction
    edges,mult = graph(lanes,depth)
    scale = 1 << 28
    f = np.full(len(edges),scale,np.int64)
    def step(w):
        return (w[edges]*mult).sum(axis=2).max(axis=1)
    for _ in range(steps):
        u = step(f)
        assert int(u.max())*scale < 1 << 63
        f = (u*scale)//u.max()
    v = step(f)
    ratio = max(Fraction(int(x),(1 << lanes)*int(y)) for x,y in zip(v,f))
    assert min(f)>0 and all(int(x)*ratio.denominator <= (1 << lanes)*int(y)*ratio.numerator
                            for x,y in zip(v,f))
    return len(f),ratio

if __name__=='__main__':
    for lanes,depth in ((2,5),(3,5),(3,4)):
        states,ratio = certify(lanes,depth)
        print(lanes,depth,states,states*(1 << lanes),ratio)
