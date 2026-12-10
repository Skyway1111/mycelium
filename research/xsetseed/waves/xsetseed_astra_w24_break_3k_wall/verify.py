"""Run the C++ joins against an independent vectorized oracle. Python 3.10+, NumPy 2.x."""
import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
NATIVE = (0xbf58476d1ce4e5b9, 0x94d049bb133111eb, 0x9e3779b97f4a7c15)
U = np.uint64

def apply(cols, x):
    out = 0
    while x:
        bit = x & -x
        out ^= cols[bit.bit_length()-1]
        x -= bit
    return out

def invertible(n, rng):
    cols = [1 << i for i in range(n)]
    for _ in range(8*n):
        i, j = rng.sample(range(n), 2)
        cols[i] ^= cols[j]
    return cols

def table(cols):
    padded = list(cols) + [0]*((-len(cols)) % 8)
    out = []
    for i in range(0, len(padded), 8):
        out.append(np.array([apply(padded[i:i+8], x) for x in range(256)], dtype=U))
    return out

def obs(tabs, x):
    out = np.zeros_like(x)
    for i, t in enumerate(tabs):
        out ^= t[(x >> (8*i)) & 255]
    return out

@dataclass
class Case:
    n: int
    k1: int
    k2: int
    g: int
    start: int
    h: int
    target: int
    active: tuple
    base: tuple
    cols: tuple
    plant: int | None

def fixture(n, kind, short=False, unit=False):
    rng = Random(0x24B*n + {'dense':0, 'split':3, 'asym':2}[kind]+29*short)
    mask = (1<<n)-1
    a,b = (30*n+32)//64,(27*n+32)//64
    k1,k2,g = NATIVE if n==64 else (rng.getrandbits(n)|1,rng.getrandbits(n)|1,rng.getrandbits(n)|1)
    if unit: k1=1
    seed = rng.getrandbits(n)
    def f(x):
        y = ((x^(x>>a))*k1) & mask
        return ((y^(y>>b))*k2) & mask
    x1,x2 = f(seed),f((seed+g)&mask)
    width = 16 if n==64 else n
    inds = [sorted(rng.sample(range(n),width)) for _ in range(2)]
    active = tuple(sum(1<<i for i in v) for v in inds)
    base = (x1 & ~active[0], x2 & ~active[1])
    row_basis = invertible(n, rng)
    cols = [[0]*n for _ in range(2)]
    local = [invertible(width,rng),invertible(width,rng)]
    for s in range(2):
        for j,pos in enumerate(inds[s]):
            if kind=='dense':
                c = local[s][j]
            elif kind=='asym':
                c = local[s][j] if s==0 else rng.randrange(4)
            else:
                c = (1<<j) if (j < (width+1)//2) == (s==0) else 0
            cols[s][pos]=apply(row_basis,c)
    # On native sections the pinned columns complete the rank of the full observation.
    unused=[(s,i) for s in range(2) for i in range(n) if i not in inds[s]]
    rng.shuffle(unused)
    for j,(s,i) in enumerate(unused):
        cols[s][i]=row_basis[width+j] if j<n-width else rng.getrandbits(n)
    target=apply(cols[0],x1)^apply(cols[1],x2)
    h = (3 if unit else 9) if short else n-a+2
    v=seed^(seed>>a)
    other=(seed+g)&mask
    center=(other^(other>>a))-v
    start=(center-rng.randrange(1<<h) if short else g-(1<<(n-a+1))) & mask
    return Case(n,k1,k2,g,start,h,target,active,base,cols,seed)

def wide_four():
    z=fixture(64,'split')
    rng=Random(24464)
    pos=[sorted(rng.sample(range(61),13))+[61,62,63] for _ in range(2)]
    active=tuple(sum(1<<i for i in row) for row in pos)
    mask=(1<<64)-1
    u=z.plant
    def output(x):
        y=(x^(x>>30))*z.k1 & mask
        return (y^(y>>27))*z.k2 & mask
    xs=(output(u),output((u+z.g)&mask))
    cols=[[0]*64 for _ in range(2)]
    basis=invertible(64,rng)
    used=0
    for side in range(2):
        # Distinct observed subspaces leave three prefix and two suffix choices per shore.
        for i in pos[side][:10]+[61]:
            cols[side][i]=basis[used]; used+=1
    pinned=[(s,i) for s in range(2) for i in range(64) if not (active[s]>>i)&1]
    for s,i in pinned:
        cols[s][i]=basis[used] if used<64 else rng.getrandbits(64)
        used+=1
    return replace(z,cols=cols,active=active,base=tuple(x&~m for x,m in zip(xs,active)),
                   target=apply(cols[0],xs[0])^apply(cols[1],xs[1]))

def oracle(z):
    n=z.n
    mask=U((1<<n)-1)
    a,b=(30*n+32)//64,(27*n+32)//64
    k1,k2,g=map(U,(z.k1,z.k2,z.g))
    i1,j2=U(pow(z.k1,-1,1<<n)),U(pow(z.k2,-1,1<<n))
    tabs=list(map(table,z.cols))
    def mix(v):
        y=(v*k1)&mask
        return ((y^(y>>b))*k2)&mask
    def reverse(v,s):
        # Original shift repeated by every multiple of s, independent from C++ doubling.
        out=v.copy()
        for j in range(s,n,s): out ^= v>>j
        return out
    d=z.active[0].bit_count()
    pos=[i for i in range(n) if z.active[0]>>i&1]
    result=[]
    for start in range(0,1<<d,1<<17):
        t=np.arange(start,min(1<<d,start+(1<<17)),dtype=U)
        if n==64:
            x=np.full_like(t,U(z.base[0]))
            for k,i in enumerate(pos): x |= ((t>>k)&1)<<i
            u=reverse((reverse((j2*x)&mask,b)*i1)&mask,a)
        else:
            u=t
        other=(u+g)&mask
        vl=u^(u>>a)
        vh=other^(other>>a)
        xl,xr=mix(vl),mix(vh)
        if n==64 and not np.array_equal(x,xl): raise AssertionError("native left permutation")
        okay=(((xr ^ U(z.base[1])) & (mask ^ U(z.active[1])))==0)
        okay &= (((vh-vl-U(z.start))&mask) < U(1<<z.h))
        okay &= ((obs(tabs[0],xl)^obs(tabs[1],xr))==U(z.target))
        result.extend(map(int,u[okay]))
    result.sort()
    assert z.plant is None or z.plant in result
    return result

def serialize(z,p,h0,hl,hr):
    data=[z.n,p,h0,hl,hr,z.k1,z.k2,z.g,z.target,z.start]
    for side in range(2): data.extend([z.active[side],z.base[side],*z.cols[side]])
    return ' '.join(map(str,data))

def run(z,mode,p,h0,hl,hr,expected):
    args=[str(HERE/'.middle')]
    if mode.startswith('local'): args.append(mode[-1])
    proc=subprocess.run(args,input=serialize(z,p,h0,hl,hr),text=True,capture_output=True,check=True)
    head,*words=proc.stdout.splitlines()
    records,lifts,ans=map(int,head.split())
    found=list(map(int,words))
    if found!=expected or len(found)!=ans:
        raise AssertionError((z.n,mode,expected,found))
    return [z.n, mode, p, h0, hl, hr, 1<<z.active[0].bit_count(),records,lifts,ans]

def cases(n):
    core=fixture(n,'split' if n%2==0 else 'dense',short=n==64)
    h=core.h
    p=(n*56+32)//64 if n!=64 else 43
    for name,sp,i,j in [('pool',p,0,0),('hybrid',p,1,1),('local3',p,0,0),('local4',p,0,0)]:
        yield core,name,sp,h-i-j,i,j
    # Split-rank observations exercise both nontrivial pair streams at all reduced widths.
    split=fixture(n,'split',short=n==64)
    yield split,'ss4', (n-2 if n!=64 else 44), 0,h//2,h-h//2
    asym=fixture(n,'asym',short=n==64)
    yield asym,'three', (n-3 if n!=64 else 44), 0,h,0
    if n in (20,24,64):
        u=fixture(n,'split',short=True,unit=True)
        yield u,'selective-pool', (n-1 if n<64 else 46),u.h,0,0
    if n==12:
        shared=invertible(n,Random(246))
        eq=replace(core,cols=(shared,shared),g=0,start=0,h=2)
        yield replace(eq,target=1,plant=None),'empty',n-2,2,0,0
        yield replace(eq,target=0),'all',n-2,0,1,1
    if n==64:
        full=wide_four()
        yield full,'ss4-full',61,0,full.h//2,full.h-full.h//2
        for mode,hl,hr in [('pool-full',0,0),('hybrid-full',1,1)]:
            full=fixture(n,'split')
            yield full,mode,42,full.h-hl-hr,hl,hr

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--widths',type=int,nargs='+',default=[*range(12,25),64])
    parser.add_argument('--modes',nargs='+')
    parser.add_argument('--emit',nargs=2,metavar=('WIDTH','JOIN'))
    args=parser.parse_args()
    if args.emit:
        for z,mode,p,h0,hl,hr in cases(int(args.emit[0])):
            if mode==args.emit[1]:
                print(serialize(z,p,h0,hl,hr)); return
        parser.error('unknown fixture')
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('n,join,p,pooled_bits,left_bits,right_bits,oracle_points,prefixes,lifts,answers'.split(','))
    for n in args.widths:
        cache={}
        for z,mode,p,h0,hl,hr in cases(n):
            if args.modes and mode not in args.modes: continue
            key=(z.target,z.h,z.plant)
            if key not in cache: cache[key]=oracle(z)
            writer.writerow(run(z,mode,p,h0,hl,hr,cache[key]))
            sys.stdout.flush()
if __name__=='__main__': main()
