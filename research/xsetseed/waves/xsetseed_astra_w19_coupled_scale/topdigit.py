"""Global range table for the two appearances of a hidden high middle digit."""
from bisect import bisect_left
from collections import defaultdict
from hull import Elim,band,lin,mix,shifts
from adaptive import invshift
from windows import groups,intervals,low_probes,owners
import numpy as np


def table(h,b,k,width,U,extra,delta,other_mask,other_offset,target):
    """Sort the low output offset inside the unique required upper-offset bucket."""
    Q = 1 << h
    R = 1 << width
    dm = (1 << extra)-1
    mask = (R << extra)-1
    if mask.bit_length()<=64 and h<63:
        z = np.arange(Q,dtype=np.uint64)
        K = np.uint64(k&mask)
        f = (K*((z^np.uint64(U))+(z << b)))&np.uint64(mask)
        y = (K*(((z+np.uint64(delta))&np.uint64(dm))^np.uint64(other_mask))+np.uint64(other_offset))&np.uint64(dm)
        bucket = ((y^np.uint64(target))-(f >> width))&np.uint64(dm)
        values = (bucket << width)|(f&np.uint64(R-1))
        indices = values.argsort(kind='stable')
        order = indices.astype(np.min_scalar_type(Q-1))
        values = values[indices].astype(np.min_scalar_type(mask))
        def query(lo,hi):
            i = len(values) if lo>mask else int(values.searchsorted(values.dtype.type(lo)))
            j = len(values) if hi>mask else int(values.searchsorted(values.dtype.type(hi)))
            return map(int,order[i:j])
    else:
        values = []
        for z in range(Q):
            f = k*((z^U)+(z << b))&mask
            y = (k*(((z+delta)&dm)^other_mask)+other_offset)&dm
            bucket = ((y^target)-(f >> width))&dm
            values.append(((bucket << width)|(f&(R-1)),z))
        values.sort()
        def query(lo,hi):
            i,j = bisect_left(values,(lo,)),bisect_left(values,(hi,))
            return (values[k][1] for k in range(i,j))
    return query


def solve(n,k1,k2,G,left,right,target,p,h,split,counts,base=0,free=None,extra=0):
    a,b = shifts(n)
    N = 1 << n
    mask = N-1
    free = mask if free is None else free
    w = (n-p)//2
    e0 = p+w
    e = n-b-h
    J = e+w
    assert (n-p)%2==0 and p<=e<=e0 and e0<=J<=J+extra<=n
    assert 0<=split<=h<=min(a,b) and b+p<=n-h and p<=w
    expected = [left[j]^left[w+j] if j<p else left[p+(j-p+w)%(n-p)] for j in range(n)]
    assert right==expected
    normal = Elim(left)
    assert not normal.kernel
    _,t = normal.reduce(target)
    lm = (1 << (n-h))-1
    pm = (1 << p)-1
    assert extra<=h
    hm = (1 << h)-1
    dm = (1 << extra)-1
    extra_target = (t >> J)&dm
    qr = 1 << (J-e)
    km = (1 << (J-e0))-1
    cover = 1 << (e0-e)
    inv2 = pow(k2,-1,1 << p)
    inv1 = pow(k1,-1,N)
    parts = owners(n,a,h,split)
    seam = next((i for i,(lo,_,_) in enumerate(parts) if lo==n-h),None)
    maskA = sum(band(lo,hi) for lo,hi,who in parts if who)
    menus = {}
    for phase in range(1 << (len(parts)-1)):
        carry = phase << 1
        A = groups(n,k1,G,parts,1,carry,base,free,h)
        if not A:
            continue
        B = groups(n,k1,G,parts,0,carry,base,free,h)
        if not B:
            continue
        counts[0] += len(A)
        counts[1] += len(B)
        tags = defaultdict(list)
        lows = set()
        for l,r in B:
            key = l&pm,r&pm,(l >> b)&pm,(r >> b)&pm
            tags[key].append((l,r))
            lows.add(key[:2])
        for al,ar in A:
            for tag in low_probes(p,inv2,t,al,ar,lows,b):
                for bl,br in tags.get(tag,()):
                    counts[2] += 1
                    yl,yr = (al+bl)&lm,(ar+br)&lm
                    wl,wr = yl^(yl >> b),yr^(yr >> b)
                    if (k2*wl^(k2*wr)^t)&pm:
                        continue
                    U = (wl >> e)&hm
                    fixed = wl^(U << e)
                    high = ((t >> e0)^((k2*wr) >> p))&km
                    offset = (k2*fixed) >> e
                    low_offset = offset&(qr-1)
                    start = (high << (e0-e))-low_offset
                    raw_carries = ((carry >> seam & 1,) if seam is not None else (0,1)) if extra else (0,)
                    slices = []
                    for lo,hi in intervals(start,cover,qr):
                        cut = qr-low_offset
                        if lo<min(hi,cut):
                            slices.append((lo,min(hi,cut),0))
                        if max(lo,cut)<hi:
                            slices.append((max(lo,cut),hi,1))
                    for cm in raw_carries:
                        delta = 0
                        if extra:
                            vl,vr = (yl*inv1)&lm,(yr*inv1)&lm
                            delta = (k1*((G >> (n-h))+cm)+(k1*vr >> (n-h))-(k1*vl >> (n-h)))&dm
                        um = (wr >> e)&dm
                        ro = (k2*(wr^(((wr >> e)&hm) << e)) >> e)&dm
                        key = U,delta,um,ro
                        if key not in menus:
                            menus[key] = table(h,b,k2,w,U,extra,delta,um,ro,extra_target)
                        def candidates():
                            for lo,hi,c in slices:
                                shift = (((offset >> w)+c)&dm)*qr
                                yield from menus[key](shift+lo,shift+hi)
                        for z in candidates():
                            counts[3] += 1
                            y = yl|(z << (n-h))
                            u = invshift((y*inv1)&mask,a,n)
                            if u&~free!=base:
                                continue
                            if extra and ((u&lm)+(G&lm)) >> (n-h)!=cm:
                                continue
                            other = (u+G)&mask
                            if lin(left,k2*(y^(y >> b))&mask)^lin(right,mix(other,n,k1,k2))!=target:
                                continue
                            if any(((((u&((1 << lo)-1))+(G&((1 << lo)-1))) >> lo)&1)
                                   !=((carry >> i)&1) for i,(lo,_,_) in enumerate(parts)):
                                continue
                            def owned(v,where):
                                v &= where
                                return k1*(v^(v >> a))&lm
                            if (owned(u,maskA),owned(other,maskA),owned(u,mask^maskA),owned(other,mask^maskA))==(al,ar,bl,br):
                                yield u
