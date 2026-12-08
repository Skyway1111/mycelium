"""Two-owner carry groups and indexed reporting of high-output digit intervals."""
from bisect import bisect_left
from collections import defaultdict
from hull import Elim,band,lin,mix,shifts
from adaptive import gray,pos
from dense import local_records,windows


class RangeIndex:
    def __init__(self,points):
        self.order = sorted(points)
        self.xs = [x for x,_,_ in self.order]
        self.size = 1 << (len(points)-1).bit_length()
        self.nodes = [[] for _ in range(2*self.size)]
        for i,(_,y,record) in enumerate(self.order):
            self.nodes[self.size+i] = [(y,record)]
        for i in range(self.size-1,0,-1):
            self.nodes[i] = sorted(self.nodes[2*i]+self.nodes[2*i+1])
    def rect(self,x0,x1,y0,y1):
        lo = self.size+bisect_left(self.xs,x0)
        hi = self.size+bisect_left(self.xs,x1)
        while lo<hi:
            cuts = []
            if lo & 1:
                cuts.append(lo)
                lo += 1
            if hi & 1:
                hi -= 1
                cuts.append(hi)
            for i in cuts:
                rows = self.nodes[i]
                begin,end = bisect_left(rows,(y0,)),bisect_left(rows,(y1,))
                for j in range(begin,end):
                    yield rows[j][1]
            lo //= 2
            hi //= 2


def intervals(start,length,Q):
    start %= Q
    if length==Q:
        return [(0,Q)]
    if start+length<=Q:
        return [(start,start+length)]
    return [(start,Q),(0,start+length-Q)]


def owners(n,a,ha,hb):
    residues = {j % a for j in range(n-ha,n-hb)}
    flags = [int(i % a in residues) for i in range(n)]
    cuts = [0]+[i for i in range(1,n) if flags[i]!=flags[i-1]]+[n]
    return [(lo,hi,flags[lo]) for lo,hi in zip(cuts,cuts[1:])]


def groups(n,k1,G,parts,owner,phases,base,free,hide):
    table = defaultdict(list)
    mask = (1 << (n-hide))-1
    if n<=64:
        for words,ys,zs in local_records(n,k1% (1 << n),G,parts,owner,phases,base,free):
            for raw,l,r in zip(words,ys,zs):
                x,y = int(l),int(r)
                table[x&mask,y&mask].append((int(raw),x,y))
        return table
    a,_ = shifts(n)
    owned = sum(band(lo,hi) for lo,hi,who in parts if who==owner)
    steps = [(i,lo,hi,(1 << (hi-lo))-1) for i,(lo,hi,who) in enumerate(parts) if who==owner]
    for _,bits in gray([1 << i for i in pos(owned&free)]):
        raw = (owned&base)|bits
        other = 0
        for i,lo,hi,digit in steps:
            total = ((raw >> lo)&digit)+((G >> lo)&digit)+(phases >> i & 1)
            if hi<n and total >> (hi-lo) != (phases >> (i+1)&1):
                break
            other |= (total&digit) << lo
        else:
            x,y = k1*(raw^(raw >> a)),k1*(other^(other >> a))
            table[x&mask,y&mask].append((raw,x,y))
    return table


def shift_params(n,b,k2,cut,length,low,other):
    """Constants in the variable middle digit, before XOR, before and after multiplication."""
    at = cut+b
    mask = (1 << length)-1
    y = low+other
    C = ((other >> at)+(((low % (1 << at))+(other % (1 << at))) >> at)) & mask
    U = (y >> cut) & mask
    w = (y^(y >> b)) % (1 << cut)
    V = (k2*w >> cut) & mask
    return C,U,V,k2*w % (1 << cut)


def low_probes(p,J,t,al,ar,lows,b):
    Q = 1 << p
    pm = Q-1
    probes = set()
    for dl,dr in lows:
        for xl in range(Q):
            xh = xl^(t&pm)
            wl = ((J*xl&pm)^((al+dl)&pm))-(al >> b)
            wr = ((J*xh&pm)^((ar+dr)&pm))-(ar >> b)
            for cl in (0,1):
                for cr in (0,1):
                    probes.add((dl,dr,(wl-cl)&pm,(wr-cr)&pm))
    return probes


def solve(n,k1,k2,G,left,right,target,p,ha,hb,counts,base=0,free=None):
    """Representative prefix, rectangle query on A, and exact digit lookup on B."""
    a,b = shifts(n)
    mask = (1 << n)-1
    free = mask if free is None else free
    E = n-b
    e0 = (n+p)//2
    e1,e2 = E-ha,E-hb
    assert (n-p)%2==0 and 0<=hb<=ha<=min(a,b) and p<=e1<=e0<=e2<=E
    assert p+E-e0<=min(e1,(n-p)//2)
    inv = Elim(left)
    assert not inv.kernel
    miss,t = inv.reduce(target)
    assert not miss
    w = (n-p)//2
    expected = [left[j]^left[w+j] if j<p else left[p+(j-p+w)%(n-p)] for j in range(n)]
    assert right==expected
    QP = 1 << p
    pm = QP-1
    J = pow(k2,-1,QP)
    span = ha-hb
    Q = 1 << span
    sub = (1 << hb)-1
    jB = pow(k2,-1,1 << hb)
    parts = owners(n,a,ha,hb)
    def high_target(lowL,lowH,lo,hi):
        wanted = (1 << (hi-lo))-1
        j = p+lo-e0
        return ((t >> lo)^(lowH >> j)) & wanted,((t >> j)^(lowL >> j)) & wanted
    for phase in range(1 << (len(parts)-1)):
        phases = phase << 1
        Bs = groups(n,k1,G,parts,0,phases,base,free,hb)
        if not Bs:
            continue
        As = groups(n,k1,G,parts,1,phases,base,free,ha)
        if not As:
            continue
        bins = defaultdict(list)
        lows = set()
        fullB = {}
        for (l,r),items in Bs.items():
            tag = (l&pm,r&pm,(l >> b)&pm,(r >> b)&pm)
            bins[tag].append((l,r))
            lows.add(tag[:2])
            full = defaultdict(list)
            for raw,y,z in items:
                full[(y >> (n-hb))&sub,(z >> (n-hb))&sub].append(raw)
            fullB[l,r] = full
        counts[0] += sum(map(len,As.values()))
        counts[1] += len(As)
        counts[2] += sum(map(len,Bs.values()))
        counts[3] += len(Bs)
        for (al,ar),members in As.items():
            probes = low_probes(p,J,t,al,ar,lows,b)
            menus = {}
            for tag in probes:
                for bl,br in bins.get(tag,()):
                    cl,ul,vl,ll = shift_params(n,b,k2,e1,span,al,bl)
                    cr,ur,vr,rr = shift_params(n,b,k2,e1,span,ar,br)
                    counts[4] += 1
                    if (ll^rr^t)&pm:
                        continue
                    demand_l,demand_r = high_target(ll,rr,e0,e2)
                    start = e0-e1
                    il = intervals((demand_l << start)-vl,1 << start,Q)
                    ir = intervals((demand_r << start)-vr,1 << start,Q)
                    key = cl,ul,cr,ur
                    if key not in menus:
                        pts = []
                        for item in members:
                            _,y,z = item
                            x = k2*((((y >> (n-ha))+cl) % Q)^ul) % Q
                            h = k2*((((z >> (n-ha))+cr) % Q)^ur) % Q
                            pts.append((x,h,item))
                        menus[key] = RangeIndex(pts)
                    tree = menus[key]
                    for x0,x1 in il:
                        for y0,y1 in ir:
                            for rawA,yl,yr in tree.rect(x0,x1,y0,y1):
                                counts[5] += 1
                                cl2,ul2,vl2,ll2 = shift_params(n,b,k2,e2,hb,bl,yl)
                                cr2,ur2,vr2,rr2 = shift_params(n,b,k2,e2,hb,br,yr)
                                tl,tr = high_target(ll2,rr2,e2,E)
                                ylB = ((((tl-vl2)*jB)&sub)^ul2)-cl2
                                yrB = ((((tr-vr2)*jB)&sub)^ur2)-cr2
                                for rawB in fullB[bl,br].get((ylB&sub,yrB&sub),()):
                                    u = rawA|rawB
                                    counts[6] += 1
                                    if lin(left,mix(u,n,k1,k2))^lin(right,mix(u+G,n,k1,k2))==target:
                                        yield u
