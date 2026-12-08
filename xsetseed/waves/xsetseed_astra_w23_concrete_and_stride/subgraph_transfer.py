"""Search and directly verify inclusions of physical graphs under independent XOR shifts and top shears."""
import argparse
import csv
from collections import defaultdict
from functools import lru_cache
import numpy as np
from iso_catalogue import HERE,canonical,relation,keys_for,areas,transfers,degrees


def shear(x,L,flag):
    return x^(((x>>(L-2))&flag)<<(L-1))


def inclusion(A,B):
    n=len(A);z=np.arange(n,dtype=np.int32);ac=A.sum(1);bc=B.sum(1)
    if np.any(np.sort(ac)>np.sort(bc)):return None
    biases=z
    for d in np.argsort(-ac):
        if ac[d]==0:break
        biases=biases[bc[biases^d]>=ac[d]]
        if not len(biases):return None
    active=np.flatnonzero(ac)
    for bias in biases:
        # Each matched difference is a translate-containment problem on its left vertices.
        live=z
        for d in active[np.argsort(bc[active^bias]-ac[active])]:
            other=B[d^bias]
            if bc[d^bias]==n:continue
            xs=np.flatnonzero(A[d])
            if len(live)<=8:
                live=np.array([u for u in live if other[xs^u].all()],dtype=np.int32)
            else:
                for x in xs:
                    live=live[other[live^x]]
                    if not len(live):break
            if not len(live):break
        if len(live):return int(live[0]),int(live[0]^bias)
    return None


def check_small():
    rng=np.random.default_rng(231944);count=0
    for n in (4,8,16):
        z=np.arange(n)
        for i in range(40):
            src=rng.random((n,n))<.3;dst=rng.random((n,n))<.45
            if i%2:
                u,v=rng.integers(n,size=2)
                dst|=src[z[:,None]^u,z^v]
            x,y=np.where(src)
            valid=[(u,v) for u in z for v in z if dst[x^u,y^v].all()]
            observed=inclusion(src[z[None,:],z[:,None]^z],dst[z[None,:],z[:,None]^z])
            assert (observed in valid) if valid else (observed is None)
            count+=1
    print(count,'shift searches agreed with exhaustive map enumeration')


def work(L):
    n=1<<L;z=np.arange(n,dtype=np.int32);step=transfers();catalog={}
    for line in (HERE/'tmp'/'bulk-patterns.txt').read_text().splitlines():
        width,s,t,g,c=map(int,line.split())
        if L==width:catalog[canonical(L,s,t)[:2]]=g,c
    keys=keys_for(L);area=dict(zip(keys,areas(L,keys,step),strict=True))
    donors=sorted(catalog,key=lambda key:(-catalog[key][0],catalog[key][1],key))
    @lru_cache(None)
    def deg(key):return np.sort(degrees(L,*key,step))
    @lru_cache(24)
    def direct(key):return relation(L,*key)
    @lru_cache(96)
    def diffs(key,left,right):
        G=direct(key);a=shear(z,L,left);b=shear(z,L,right)
        return G[a[None,:],b[z[:,None]^z]]
    found=[];tested=0;maps=0;recipient_count=0
    for dest in keys:
        old=catalog.get(dest,(0,0))[0]
        candidates=[k for k in donors if catalog[k][0]>old and area[k]>=area[dest]]
        if not candidates:continue
        candidates=[k for k in candidates if np.all(deg(dest)<=deg(k))]
        if not candidates:continue
        recipient_count+=1
        A=diffs(dest,0,0)
        for origin in candidates:
            tested+=1;hit=None
            for l,r in [(0,0),(0,1),(1,0),(1,1)]:
                maps+=1;hit=inclusion(A,diffs(origin,l,r))
                if hit is not None:break
            if hit is None:continue
            u,v=hit;x,y=np.where(direct(dest))
            assert direct(origin)[shear(x^u,L,l),shear(y^v,L,r)].all()
            gain,cost=catalog[origin]
            found.append((L,*dest,*origin,l,r,u,v,old,gain,cost,len(x)))
            break
    status=(L,len(keys),len(donors),recipient_count,tested,maps,len(found))
    print(*status,flush=True)
    return status,found


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('width',type=int,nargs='*');p.add_argument('--check',action='store_true')
    a=p.parse_args()
    if a.check:
        check_small()
    else:
        with (HERE/'subgraph-audit.csv').open('w') as f,(HERE/'subgraph-transfers.csv').open('w') as wf:
            out=csv.writer(f,lineterminator='\n');witness=csv.writer(wf,lineterminator='\n')
            out.writerow('width classes priced possible_targets donor_pairs maps_with_free_shifts strict_transfers'.split())
            witness.writerow('width s t donor_s donor_t shear_left shear_right xor_left xor_right old_price price cut_microbits checked_edges'.split())
            for L in a.width or (7,8,9,10):
                row,certs=work(L);out.writerow(row);witness.writerows(certs);f.flush()
