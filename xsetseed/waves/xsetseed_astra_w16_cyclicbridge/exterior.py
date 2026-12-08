"""Both unequal-mask orientations on singular affine fibers with shared completions."""
from bisect import bisect_left
from functools import lru_cache
from itertools import product
from random import Random
from collections import defaultdict
import argparse
from masks import mask, mix, near, runs, subs, undo, unequal_multiplier
from joins import affine

def run(n,reverse):
    rng=Random(16900+3*n+reverse)
    T,U,coeff,visit=unequal_multiplier(n)
    full=mask(n);P=1<<n;a,b=(30*n+32)//64,(27*n+32)//64
    assert not ((T>>b)&~T) and not ((U>>b)&~U)
    raw,middle=(U,T) if reverse else (T,U)
    J=pow(coeff,-1,P) if reverse else coeff%P
    K2=pow(J,-1,P)
    I=rng.getrandbits(n)|1;K1=pow(I,-1,P);G=rng.getrandbits(n)
    @lru_cache(maxsize=None)
    def anchors(x):
        return {undo(w,b)&full&~middle for w in visit(x,reverse)}
    W=2*mask(n-a)
    offsets={0}
    for low,width in runs(middle):
        ray={(I*(z<<low))%P for z in range(-mask(width),mask(width)+1)}
        offsets={(z+v)%P for z in offsets for v in ray}
    vals=sorted(offsets)
    def passes(z):
        i=bisect_left(vals,z)
        return min(near(z-vals[i%len(vals)],P),near(z-vals[i-1],P))<=W
    F=lambda u:mix(u,K1,K2,n,a,b)
    inverse=lambda x:undo((I*undo((J*x)%P,b))%P,a)
    seed=rng.getrandbits(n)
    pairs=affine(n,raw,F(seed),F(seed+G),rng,n==12)
    graph=defaultdict(list)
    for x,y in pairs: graph[x&~raw,y&~raw].append((x,y))
    found=set();guesses=hits=0
    for (x0,y0),points in graph.items():
        # The finite audit scans the projected bases; the report prices their packed join.
        xs,ys=anchors(x0),anchors(y0)
        true=False
        for l,r in product(xs,ys):
            guesses+=1
            if passes((I*(r-l)-G)%P): true=True;break
        for x,y in points:
            assert (undo((J*x)%P,b)&~middle) in xs
            assert (undo((J*y)%P,b)&~middle) in ys
            if true:
                hits+=1;u=inverse(x)
                if F(u+G)==y: found.add(u)
    allowed=set(pairs)
    if n==12:
        ref={u for u in range(P) if (F(u),F(u+G)) in allowed}
    else:
        def from_right(y): return (inverse(y)-G)%P
        ref={from_right(y) for x,y in allowed if F(from_right(y))==x}
    assert ref==found and seed in ref
    return n,int(reverse),len(pairs),len(graph),guesses,hits,len(found)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('widths',nargs='*',type=int)
    print('n,forward_sparse,raw_pairs,projected_bases,anchor_queries,expanded_pairs,answers',flush=True)
    for n in ap.parse_args().widths or [*range(12,25),64]:
        for reverse in (False,True):print(*run(n,reverse),sep=',',flush=True)
