"""Exact integer counts for the native range join and its worst-target certificate."""
from collections import Counter, deque
from fractions import Fraction as F
from math import log2

N = 64
M = 1 << 60
A = 0xbf58476d1ce4e5b9
K = 0x94d049bb133111eb
G = 0x9e3779b97f4a7c15
rot = 1 << 17
E = (2*rot+1)*((1<<33)-1) + rot-1 + (2<<32)
cell = 1 << 46
R = ((E+cell-1)//cell+3)*cell
P = 1 << 59


def profile(b, dp, dq):
    size = 1 << b
    groups = {(p^q, ((p+dp)^(q+dq)) % size, (p+dp)//size, (q+dq)//size)
              for p in range(size) for q in range(size)}
    return [sum(a == alpha for _, _, a, _ in groups) for alpha in (0, 1)]


def group_counts(n, b, shift, stride, suffix):
    size = 1 << b
    m = shift-b
    j = m+shift
    box = 1 << m
    gp, gq = (stride>>m)%size, (stride>>j)%size
    gs = (stride>>(m+b))%box
    charts = {(dp,dq): profile(b,dp,dq)
              for dp in {gp,(gp+1)%size} for dq in {gq,(gq+1)%size}}
    threshold = box-stride%box
    below = max(0, (threshold+31-suffix)//32)
    total = tiles = 0
    for carry, weight in enumerate([below, box//32-below]):
        dp, extra = (gp+carry)%size, (gp+carry)//size
        breaks = sorted({0, box, *[max(0,min(box,box-gs-extra-a)) for a in (0,1)]})
        for x,y in zip(breaks, breaks[1:]):
            count = sum(charts[dp,(gq+(x+gs+extra+a)//box)%size][a] for a in (0,1))
            tile_count = weight*(y-x)*(1<<(n-j-b))
            total += tile_count*count
            tiles += tile_count
    assert tiles == 1<<(n-5-2*b)
    return total


def concentration(bits, shift):
    # A free contiguous v digit at shift, counting membership in a 5-bit y register.
    period = 1<<bits
    points = sorted((A*i)%period for i in range(1<<shift))
    twice = points+[x+period for x in points]
    hi = max_count = 0
    for i,low in enumerate(points):
        while hi<len(twice) and twice[hi]-low < period//32:
            hi += 1
        max_count = max(max_count,hi-i)
    return max_count


def flow(edges, weights):
    # Integer bipartite max flow. Check the returned bound with its cut certificate.
    cap = {}
    adj = [[] for _ in range(66)]
    def edge(i,j,n):
        cap[i,j]=n; cap[j,i]=0
        adj[i].append(j); adj[j].append(i)
    for i,j in edges:
        if (64,i) not in cap: edge(64,i,weights[i])
        if (32+j,65) not in cap: edge(32+j,65,weights[j])
        edge(i,32+j,1024)
    original=cap.copy()
    f=0
    while True:
        todo=deque([64]); path={64:None}
        while todo and 65 not in path:
            i=todo.popleft()
            for j in adj[i]:
                if cap[i,j] and j not in path:
                    path[j]=i; todo.append(j)
        if 65 not in path:
            assert f==sum(n for (i,j),n in original.items() if i in path and j not in path)
            return f
        j=65; push=1024
        while j!=64:
            i=path[j]; push=min(push,cap[i,j]); j=i
        j=65
        while j!=64:
            i=path[j]; cap[i,j]-=push; cap[j,i]+=push; j=i
        f+=push


def diff(t,d):
    t1 = (t+A)%32
    return K*((t1-t)*(1<<59)+((d^t1)-(d^t))*(1<<32))%M


def chart_block_bound():
    b = 6
    # Includes both outgoing carries in every block, even if the next block discards them.
    high = max(sum(profile(b,p,q)) for p in range((1<<b)+1) for q in range((1<<b)+1))
    assert high == 1918
    gamma = 2-log2(high)/b
    digit_fraction = 0.75/(6+gamma)
    print(f"universal 6-bit pairs <= {high}/4096, gamma={gamma:.12f}, "
          f"digit/n={digit_fraction:.12f}, scaled exponent/n={1-gamma*digit_fraction:.12f}")


def certificate():
    dmax,tmax=concentration(32,19),concentration(27,17)
    assert (dmax,tmax)==(16389,4117)
    weights=Counter(diff(t,d) for t in range(32) for d in range(32))
    ds=list(weights); assert len(ds)==32
    atoms=[(((rot+1)*x+rot*y)%M,i,j) for i,x in enumerate(ds) for j,y in enumerate(ds)]
    totals=[group_counts(64,6,30,G,r) for r in range(32)]
    groups,tiles=max(totals),1<<47
    anchors=5*64*tiles
    box=1<<29
    low_counts=[box//32-(box-G%box+31-r)//32 for r in range(32)]
    coverage=F(min(low_counts),box//32)*F(((G>>30)%box)+1,box)
    print(f"native groups over 32 suffixes min={min(totals)} max={groups} "
          f"log2max={log2(groups):.9f} per-tile-max=1000 anchors={anchors}")
    pset={(G>>24)%64, ((G>>24)+1)%64}; qset={(G>>54)%64, ((G>>54)+1)%64}
    assert max(sum(max(profile(6,p,q)[a] for q in qset) for a in (0,1)) for p in pset)==1000
    print(f"difference labels={len(ds)} d-bin max={dmax}/524288 t-bin max={tmax}/131072 "
          f"eligible fraction >= {coverage} = {float(coverage):.10f}")
    radii={'sorted':E, 'bitslice14':R, 'packed16':((E+(1<<44)-1)//(1<<44)+3)*(1<<44)}
    for name,radius in radii.items():
        limits=[]
        for sign in [-1,1]:
            edges=[(i,j) for z,i,j in atoms if min((z-sign*(1<<55))%M,(sign*(1<<55)-z)%M)
                   <=2*radius+(1<<25)]
            limits.append(flow(edges,[weights[d] for d in ds]))
        general=max(flow([(i,j) for z,i,j in atoms if (z-start)%M<=4*radius],
                         [weights[d] for d in ds]) for start in {z for z,_,_ in atoms})
        for mode,limit in [('axis',max(limits)),('any_odd_det',general)]:
            ambiguous=F(limit*dmax*tmax,1<<36)
            checks=P-(P//2)*(coverage-ambiguous)
            expected=radius+1  # odd target labels on the effective 60-bit ring
            prep=(1<<52) if name=='sorted' else (2*(1<<19)*64+4096)
            work=checks+groups+anchors+prep
            avgwork=expected+groups+anchors+prep
            print(f"{mode} {name} radius={radius} flow={limit}/1024 checks<={int(checks)} "
                  f"log2={log2(checks):.9f} frac={float(checks/P):.9f} "
                  f"mean_checks_log2={log2(expected):.9f} sum_items_log2={log2(work):.9f} "
                  f"mean_sum_items_log2={log2(avgwork):.9f}")
            if mode=='axis' or name!='bitslice14': assert work<P
    # Recheck exact group arithmetic against literal enumeration of every tile on a toy instance.
    n,b,a=20,2,9
    m=a-b;j=m+a;mask=(3<<m)|(3<<j)
    for residue in (0,8,31):
        total=0
        for base in range(residue,1<<n,32):
            if base&mask: continue
            rows=set()
            for p in range(4):
                for q in range(4):
                    u=base|(p<<m)|(q<<j)
                    v=(u+G) % (1<<n)
                    rows.add((p^q,((v>>m)^(v>>j))%4, v&~mask))
            total+=len(rows)
        # Distinct carry transcripts may share identical translated outside words only
        # on degenerate layouts. These toy gap/high fields preserve both carries.
        assert total==group_counts(n,b,a,G,residue)
    chart_block_bound()


if __name__=='__main__':
    certificate()
