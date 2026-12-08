"""Two opposite lookups for a structured first multiplier and arbitrary final multiplier."""
from collections import defaultdict
from random import Random
import sys
import numpy as np
from single import (affine,bits,coeff,extend,invshift,kernel,mask,mix,run_projection,runs,
                    span,subs,xor_cut)

def compose(A,B):return {x:{z for y in ys for z in B[y]} for x,ys in A.items()}
def transpose(A):
    back={x:set() for x in A}
    for x,ys in A.items():
        for y in ys:back[y].add(x)
    return back

def relation(n,a,b,P,Q,G,T,k):
    full=mask(n);S=full^T
    alltags=list(subs(T))
    shift=lambda d:{x:xor_cut(n,S,x,d,False) for x in alltags}
    mul={x:run_projection(n,S,x,P,Q,0,n) for x in alltags}
    pre=compose(compose(shift(a),mul),shift(b))
    plus={}
    for x in alltags:
        ys={0}
        for i,w in runs(T):
            ys={v|((((G>>i)+(x>>i)+c)&mask(w))<<i)
                for v in ys for c in ((0,1) if i else (0,))}
        plus[x]=ys
    cover=compose(compose(transpose(pre),plus),pre)
    pos=list(bits(T&mask(n-k)));size=1<<len(pos)
    table=np.zeros((size,size),dtype=bool)
    def compact(v):
        out=v*0
        for j,i in enumerate(pos):out|=((v>>i)&1)<<j
        return out
    for x,ys in cover.items():
        for y in ys:table[compact(x),compact(y)]=True
    return compact,table

def run(n,native=False):
    rng=Random(170091+n);N=1<<n;m=N-1
    a=(30*n+32)//64;b=(27*n+32)//64;k=max(2,n//3) if n<64 else 10
    P,Q=({0:3},{0:13}) if native else ({0:3,n//2:-1},{0:13,n-2:1})
    k1=coeff(P)*pow(coeff(Q),-1,N)%N;k2=rng.getrandbits(n)|1
    G=rng.getrandbits(n);J=pow(k2,-1,N);I=pow(k1,-1,N)
    F=lambda u:mix(u,k1,k2,n,a,b)
    back=lambda x:invshift(I*invshift(J*x&m,b,n)&m,a,n)
    # Finite arcs of bounded size, with clipped as well as retained shift copies.
    T=(1|(1<<b)|(1<<(2*b)))&m
    V=(T<<1)&m
    if n>=18:T|=1<<(b+3);V|=1<<(b+4)
    if native:T,V=mask(7)<<(n-b),mask(7)<<(n-b+7)
    assert T&V==0
    c,D=relation(n,a,b,P,Q,G,T,k);f,E=relation(n,a,b,P,Q,G,V,k)
    seed=rng.getrandbits(n)
    if not native:
        # The same exterior is shared by all high completions in this affine chart.
        obs=lambda x:(x^(x<<1))&m
        target=obs(F(seed))^F(seed+G)
        if n%4==0:target=rng.getrandbits(n)
        found=set();reference=set();proposed=0
        for lo in range(0,N,1<<17):
            u=np.arange(lo,min(lo+(1<<17),N),dtype=np.uint64)
            reference.update(map(int,u[(obs(F(u))^F(u+G))==target]))
        low=n-k;tot=1<<low;high=np.arange(1<<k,dtype=np.uint64)<<low
        for start in range(0,tot,2048):
            base=np.arange(start,min(start+2048,tot),dtype=np.uint64);other=obs(base)^target
            A=(J*base)&m;B=(J*other)&m
            good=D[c(A),c(B)]&E[f(A),f(B)]
            x=base[good,None]|high;y=obs(x)^target;u=back(x);proposed+=x.size
            found.update(map(int,u[F(u+G)==y]))
        assert found==reference
        return n,N,int(D.sum()),int(E.sum()),proposed,len(found)
    # Real private and shared directions on a native singular affine slice.
    pairs=affine(n,mask(k)<<(n-k),F(seed),F(seed+G),rng,False)
    z0=(pairs[0][0]<<n)|pairs[0][1];cols=extend({},[((x<<n)|y)^z0 for x,y in pairs])
    ext=mask(n-k);L=lambda z:(z>>n)&ext;R=lambda z:z&ext
    common=kernel(cols,lambda z:(L(z)<<n)|R(z));base={}
    extend(base,common);ll=extend(base,kernel(cols,R));rr=extend(base,kernel(cols,L))
    outer=extend(base,cols);shared=span(common);found=set();proposals=0
    for q in span(outer):
        z=z0^q;index=defaultdict(list)
        for du in span(ll):
            x=(J*L(z^du))&m
            for h in np.flatnonzero(D[c(x)]):index[int(h),f(x)].append(du)
        for dv in span(rr):
            y=J*R(z^dv)&m
            for h in np.flatnonzero(E[:,f(y)]):
                for du in index.get((c(y),int(h)),()):
                    for dc in shared:
                        pair=z^du^dv^dc;u=back(pair>>n);proposals+=1
                        if F(u+G)==(pair&m):
                            assert u not in found;found.add(u)
    ref={(back(y)-G)&m for x,y in pairs if F(back(y)-G)==x}
    assert found==ref and seed in found
    return n,len(pairs),int(D.sum()),int(E.sum()),proposals,len(found)

if __name__=='__main__':
    print('n,reference_points,first_tag_edges,second_tag_edges,proposals,answers',flush=True)
    for n in list(map(int,sys.argv[1:])) or [*range(12,25),64]:
        print(*run(n,n==64),sep=',',flush=True)
