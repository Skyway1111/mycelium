"""Global digit lookup with shared XOR masks and an optional opposite high band."""
from bisect import bisect_left
from collections import defaultdict
from common import Elim, band, invshift, lin, mix, shifts
from windows import groups, intervals, low_probes, owners, RangeIndex
import numpy as np


def tables(h,b,k,w,j,U,delta,R,V,extra_target,opposite):
    mask=(1<<h)-1
    wm=(1<<w)-1
    jm=(1<<j)-1
    prec=((1<<j)<<w)-1
    if opposite:
        points=[]
        for y in range(1<<h):
            z=y^U
            right=(z+delta)&mask
            f=k*(y+(z<<b))&wm
            other=k*((right^R)+(right<<b))&wm
            points.append((f,other,y))
        index=RangeIndex(points)
        def query(lo,hi,bucket,other):
            for a,c in other:
                yield from index.rect(lo,hi,a,c)
        return query
    def point(y):
        z=y^U
        f=k*(y+(z<<b))&prec
        other=(k*(((z+delta)&jm)^R)+V)&jm
        return ((((extra_target^other)-(f>>w))&jm)<<w)|(f&wm)
    if h<63 and w+j<=64:
        y=np.arange(1<<h,dtype=np.uint64)
        z=y^np.uint64(U)
        kk=np.uint64(k&prec)
        f=kk*(y+(z<<b))&np.uint64(prec)
        low=(kk*(((z+np.uint64(delta))&np.uint64(jm))^np.uint64(R))+np.uint64(V))&np.uint64(jm)
        keys=(((low^np.uint64(extra_target))-(f>>w))&np.uint64(jm))<<w|(f&np.uint64(wm))
        idx=keys.argsort(kind="stable")
        keys=keys[idx]
        def bound(value):
            return len(keys) if value>prec else int(keys.searchsorted(np.uint64(value)))
        def query(lo,hi,bucket,other):
            return map(int,idx[bound((bucket<<w)+lo):bound((bucket<<w)+hi)])
    else:
        data=sorted((point(y),y) for y in range(1<<h))
        def query(lo,hi,bucket,other):
            a=bisect_left(data,((bucket<<w)+lo,))
            c=bisect_left(data,((bucket<<w)+hi,))
            return (data[i][1] for i in range(a,c))
    return query


def report(n,k1,k2,G,left,right,target,r,h,j,counts,base=0,free=None,dual=False):
    a,b=shifts(n)
    N=1<<n
    free=N-1 if free is None else free
    w=(n-r)//2
    e0=r+w
    c=n-h
    e=c-b
    J=e+w
    assert (n-r)%2==0 and r<=e<=e0 and 0<=j<=h<=min(a,b) and J+j<=n
    assert not dual or (j==0 and e<=w)
    rows=[left[i]^left[w+i] if i<r else left[r+(i-r+w)%(2*w)] for i in range(n)]
    assert right==rows
    normal=Elim(left)
    assert not normal.kernel
    _,t=normal.reduce(target)
    mask=(1<<h)-1
    cm=(1<<c)-1
    jm=(1<<j)-1
    rm=(1<<r)-1
    wm=(1<<w)-1
    known=(1<<(e-r))-1
    span=1<<(e0-e)
    I=pow(k1,-1,N)
    inv=pow(k2,-1,1<<r)
    parts=owners(n,a,h,h//2)
    owner=sum(band(lo,hi) for lo,hi,k in parts if k)
    seam=next((i for i,(lo,_,_) in enumerate(parts) if lo==c),None)
    menus={}
    length=h if dual else min(h,max(j,w+j-b,0))
    for phase in range(1<<(len(parts)-1)):
        carries=phase<<1
        A=groups(n,k1,G,parts,1,carries,base,free,h)
        if not A:
            continue
        B=groups(n,k1,G,parts,0,carries,base,free,h)
        if not B:
            continue
        buckets=defaultdict(list)
        lows=set()
        for bl,br in B:
            key=(bl&rm,br&rm,bl>>b&rm,br>>b&rm)
            buckets[key].append((bl,br))
            lows.add(key[:2])
        for al,ar in A:
            for tag in low_probes(r,inv,t,al,ar,lows,b):
                for bl,br in buckets.get(tag,()):
                    counts[0]+=1
                    lowL,lowR=(al+bl)&cm,(ar+br)&cm
                    wl,wr=lowL^(lowL>>b),lowR^(lowR>>b)
                    if (k2*wl^k2*wr^t)&rm:
                        continue
                    U,R=wl>>e&mask,wr>>e&mask
                    V,W=k2*(wl^(U<<e))>>e,k2*(wr^(R<<e))>>e
                    high=((t>>e0)^((k2*wr)>>r))&known
                    ranges=intervals((high<<(e0-e))-(V&wm),span,1<<w)
                    other=[]
                    if dual:
                        want=((t>>r)^((k2*wl)>>r))&known
                        other=intervals((want<<(e0-e))-(W&wm),span,1<<w)
                    for carry in ((carries>>seam&1,) if seam is not None else (0,1)):
                        limit=mask if dual else jm
                        delta=(k1*((G>>c)+carry)+(k1*((I*lowR)&cm)>>c)-
                               (k1*((I*lowL)&cm)>>c))&limit
                        key=(U% (1<<length),delta,R&limit,W&jm)
                        if key not in menus:
                            counts[1]+=1<<h
                            menus[key]=tables(h,b,k2,w,j,*key,t>>J&jm,dual)
                        lookup=menus[key]
                        for lo,hi in ranges:
                            seamval=(1<<w)-(V&wm)
                            for begin,end,co in ((lo,min(hi,seamval),0),(max(lo,seamval),hi,1)):
                                if begin>=end:
                                    continue
                                for y in lookup(begin,end,((V>>w)+co)&jm,other):
                                    counts[2]+=1
                                    yl=lowL|((y^U)<<c)
                                    u=invshift((I*yl)&(N-1),a,n)
                                    if u&~free!=base or ((u&cm)+(G&cm))>>c!=carry:
                                        continue
                                    nxt=(u+G)&(N-1)
                                    if lin(left,k2*(yl^(yl>>b))&(N-1))^lin(right,mix(nxt,n,k1,k2))!=target:
                                        continue
                                    if any((((u&((1<<lo)-1))+(G&((1<<lo)-1)))>>lo)!=(carries>>i&1)
                                           for i,(lo,_,_) in enumerate(parts)):
                                        continue
                                    def owned(x,mask):
                                        x&=mask
                                        return k1*(x^(x>>a))&cm
                                    if (owned(u,owner),owned(nxt,owner),owned(u,(N-1)^owner),
                                            owned(nxt,(N-1)^owner))==(al,ar,bl,br):
                                        yield u
