"""Recover a low digit of the second-multiplier correction on a folded trace."""
from prior import band, Elim, lin, mix, pos, shifts
from common import translation


def report(n,k1,k2,G,base,free,p,z,cut,left,right,target,counts):
    """Use K1=1 (mod 2^p) and project only final positions at or above cut."""
    N = 1 << n
    mask = N-1
    a,b = shifts(n)
    correction = (k2-1)&mask
    p2 = (correction & -correction).bit_length()-1 if correction else n
    end = p+z
    assert (k1-1)%(1<<p)==0 and p <= end <= n and cut <= n
    r = max(0,cut-p2)
    assert r<=end and (r==0 or b+r<=end) and (r==0 or cut<=end)
    seam = min(cut,max(p2,n-b))
    blind = band(p2,seam) if r else 0
    deleted = list(pos(blind | band(cut,n)))
    removed = Elim([side[i] for side in (left,right) for i in deleted])
    def project(cols,word):
        return removed.reduce(lin(cols,word))[0]
    def columns(side):
        return [project(side,(1<<i)^((1<<i)>>b)) for i in range(n)]
    L,R = columns(left),columns(right)
    raw = [1<<i for i in pos(free)]
    change = [x^(x>>a) for x in raw]
    v0 = base^(base>>a)
    other = (base+G)&mask
    v1 = other^(other>>a)
    assert not (base&free) and (base+G)&free==0
    assert all(not v&~(v0^v1) for v in change)
    assert all(not (v&w) for i,v in enumerate(change) for w in change[:i])
    low = (1<<p)-1
    seen = (1<<z)-1 | band(p,end)
    if r:
        seen |= (1<<r)-1 | band(b,b+r) | band(seam,cut) | (band(seam,cut)<<b)
    outer = [i for i,v in enumerate(change) if seen & v]
    inner = [i for i,v in enumerate(change) if not seen & v]
    D = (-1-k1*(v0+v1))&mask
    rank = n-len(removed.order)
    goal = removed.reduce(target)[0]^lin(R,mask)
    rawcols = [lin(L,v&low)^lin(R,v&low) for v in change]
    innerraw = [raw[i] for i in inner]
    outerraw = [raw[i] for i in outer]
    labels = {}
    for code in range(1<<len(outer)):
        seed = base^lin(outerraw,code)
        u1 = (seed+G)&mask
        yl = k1*(seed^(seed>>a))&mask
        yr = k1*(u1^(u1>>a))&mask
        yl0,yr0 = yl% (1<<end),yr% (1<<end)
        # The low first products and their complements enter the translated strip.
        synd = lin(L,yl0)^lin(R,((~yr0)&((1<<end)-1)))
        w0,w1 = yl^(yl>>b),yr^(yr>>b)
        seams = (0,1) if blind else (0,)
        for cl in seams:
            for cr in seams:
                fixed = synd
                if r:
                    kept = band(seam,cut)
                    for side,w,ci in ((left,w0,cl),(right,w1,cr)):
                        add = ((correction*w)>>seam)+ci
                        changed = ((w>>seam)^((w>>seam)+add))<<seam
                        fixed ^= project(side,changed&kept)
                for carry in (0,1):
                    labels.setdefault((carry,cl,cr),[]).append((code|(fixed<<len(outer)),0))
    ext = len(outer)+n
    tbits = len(inner)
    width = tbits+n-end
    lcols = [0]*len(outer)+[1<<i for i in range(n)]+[rawcols[i] for i in inner]+L[end:]
    rcols = [0]*(ext+tbits)+R[end:]
    for (carry,cl,cr),group in labels.items():
        step = (((D>>end)+carry)<<(ext+tbits)) % (1<<(ext+width))
        for x in translation(ext+width,lcols,rcols,goal,step,ext,width,group,rank,counts):
            pre = x % (1<<len(outer))
            tail = (x>>ext) % (1<<tbits)
            seed = base^lin(outerraw,pre)^lin(innerraw,tail)
            yl = k1*(seed^(seed>>a))&mask
            if yl>>end != x>>(ext+tbits):
                continue
            # Also distinguish the two seam labels when end == n.
            if ((yl% (1<<end))+(D% (1<<end)))>>end != carry:
                continue
            if blind:
                actual = []
                for u in (seed,(seed+G)&mask):
                    y = k1*(u^(u>>a))&mask
                    w = y^(y>>b)
                    lowmask = (1<<seam)-1
                    actual.append(((w&lowmask)+((correction*w)&lowmask))>>seam)
                if actual != [cl,cr]:
                    continue
            if lin(left,mix(seed,n,k1,k2))^lin(right,mix(seed+G,n,k1,k2))==target:
                yield seed
