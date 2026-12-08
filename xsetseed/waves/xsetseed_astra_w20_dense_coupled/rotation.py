"""Full-precision inverse anchors on a cyclic coordinate observation."""
from collections import defaultdict
from itertools import product
import sys
from common import Elim, WAVES, band, inverse_mixer, invshift, lin, mix, shifts
sys.path.insert(0,str(WAVES/"xsetseed_astra_w3_lll"))
from lattice import lll


def rotate(x,n,w):
    return ((x<<w)|(x>>(n-w)))&((1<<n)-1)


def subsets(mask):
    value=0
    while True:
        yield value
        value=(value-mask)&mask
        if value==0:
            return


def axes(n,k1,g):
    a,b=shifts(n)
    N=1<<n
    p=n-g
    I=pow(k1,-1,N)
    windows=[(max(0,p-j),n-j) for j in range(b,n,b)]
    rays=[(I<<lo)%N for lo,hi in windows if hi>lo]
    weights=[2*((1<<(n-a))-1)]+[2*((1<<(hi-lo))-1) for lo,hi in windows if hi>lo]
    rows=[[1,*rays]]+[[0,*[N*int(i==j) for j in range(len(rays))]] for i in range(len(rays))]
    return [(r[0]//weights[0],(sum(map(abs,r))-1).bit_length()) for r in
            lll([[x*w for x,w in zip(row,weights)] for row in rows])
            if r[0] and 4*sum(map(abs,r))<N]


def phase_index(n,k1,k2,g):
    N=1<<n
    mask=N-1
    pm=(1<<(n-g))-1
    b=shifts(n)[1]
    I,J=pow(k1,-1,N),pow(k2,-1,N)
    filt=axes(n,k1,g)
    def address(x):
        return tuple((k*x&mask)>>s for k,s in filt)
    def nearby(key):
        return product(*[{(v+j)%(1<<(n-s)) for j in (-1,0,1)}
                         for v,(_,s) in zip(key,filt)])
    def anchor(low,other_high):
        y=J*low&pm
        return I*(J*(low-other_high)+invshift(y,b,n)-y)&mask
    return anchor,address,nearby


def report(n,k1,k2,G,left,right,target,g,counts,base=0,free=None):
    N=1<<n
    mask=N-1
    w=n//2
    assert 0<g<=min(w,shifts(n)[1])
    assert right==[left[(i+w)%n] for i in range(n)]
    normal=Elim(left)
    assert not normal.kernel
    _,t=normal.reduce(target)
    yield from normalized(n,k1,k2,G,t,g,counts,base,mask if free is None else free)


def normalized(n,k1,k2,G,t,g,counts,base,free):
    N=1<<n
    mask=N-1
    p=n-g
    pm=(1<<p)-1
    w=n//2
    hi=mask^pm
    private=rotate(hi,n,w)
    assert not private&hi and not free&base
    common=free&~(hi|private)
    anchor,address,next_to=phase_index(n,k1,k2,g)
    invert=inverse_mixer(n,k1,k2)
    for fixed in subsets(common):
        root=base|fixed
        buckets=defaultdict(list)
        for choice in subsets(free&hi):
            xl=root|choice
            xh=rotate(xl^t,n,n-w)
            buckets[address(anchor(xh&pm,xl&hi))].append(choice)
            counts[1]+=1
        for choice in subsets(free&private):
            xl=root|choice
            xh=rotate(xl^t,n,n-w)
            addr=address(anchor(xl&pm,xh&hi)+G)
            counts[0]+=1
            for key in next_to(addr):
                for other in buckets.get(key,()):
                    counts[2]+=1
                    x=xl|other
                    u=invert(x)
                    if x^rotate(mix(u+G,n,k1,k2),n,w)==t:
                        yield u


def block_family(A,B,E):
    """Normalized columns of [A E, A; B, 0] in low/high word order."""
    w=len(A)
    return [lin(A,E[i])|(B[i]<<w) for i in range(w)]+A


def block_report(n,k1,k2,G,left,right,target,g,A,B,E,counts,base=0,free=None):
    w=n//2
    N=1<<n
    m=(1<<w)-1
    assert n==2*w and not any(x>>(w-g) for x in E)
    assert right==[lin(left,c) for c in block_family(A,B,E)]
    normal=Elim(left)
    assert not normal.kernel
    _,t=normal.reduce(target)
    bmap=Elim(B)
    assert not bmap.kernel and not Elim(A).kernel
    bi=[bmap.reduce(1<<i)[1] for i in range(w)]
    p=n-g
    pm=(1<<p)-1
    top=band(w-g,w)
    free=N-1 if free is None else free
    assert not base&free
    tile=free&~(top|(top<<w))
    anc,address,nearby=phase_index(n,k1,k2,g)
    invert=inverse_mixer(n,k1,k2)
    for common in subsets(tile):
        origin=common|base
        P,Q=origin&m,origin>>w
        buckets=defaultdict(list)
        for dQ in subsets((free>>w)&top):
            v=Q|dQ
            raw=lin(bi,v)
            xh=raw|((P^lin(E,raw))<<w)
            ltop=((t>>w)^v)<<w
            buckets[address(anc(xh&pm,ltop&~pm))].append((ltop,xh&pm))
            counts[1]+=1
        for dP in subsets(free&top):
            v=P|dP
            low=(t&m)^lin(A,v)
            xl=low|(((t>>w)^Q)<<w)
            high=(v<<w)&~pm
            key=address(anc(xl&pm,high)+G)
            counts[0]+=1
            for nb in nearby(key):
                for ltop,rlow in buckets.get(nb,()):
                    counts[2]+=1
                    x=low|ltop
                    u=invert(x)
                    if mix(u+G,n,k1,k2)==rlow|high:
                        yield u
