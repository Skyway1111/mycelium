"""Integer induction for the worst growth of the relaxed paired carry language."""
from carry_bound import T, product_step, dominates
from pathlib import Path
import json


def layer(vectors):
    children={product_step(v,m) for v in vectors for m in T}
    kept=[]
    for v in sorted(children,key=sum,reverse=True):
        if not any(dominates(w,v) for w in kept): kept.append(v)
    return sorted(kept)


def certify():
    layers=[[(0,)+(1,)*15]]
    for j in range(16):
        layers.append(layer(layers[-1]))
    seed=layers[12:17]
    assert all(len(v)==24 for v in seed)
    assert all(e==3*d+2*b+4*a for vs in zip(*seed) for a,b,c,d,e in zip(*vs))
    domination=[]
    for i in range(24):
        for j,m in enumerate(T):
            p=next(k for k in range(24)
                  if all(dominates(seed[d+1][k],product_step(seed[d][i],m)) for d in range(4)))
            domination.append((i,j,p))
    producers=[]
    for k in range(24):
        src=next((i,j) for i in range(24) for j,m in enumerate(T)
                 if all(seed[d+1][k]==product_step(seed[d][i],m) for d in range(4)))
        producers.append((*src,k))
    return dict(start=12,recurrence=[4,2,0,3],initial_layers=seed[:4],
                dominators=domination,producers=producers)


if __name__=='__main__':
    out=certify()
    Path('carry_exact.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    lo,hi=3.,4.
    for _ in range(52):
        m=(lo+hi)/2
        if m**4>3*m**3+2*m+4:hi=m
        else:lo=m
    import math
    print(hi,math.log2(hi))
