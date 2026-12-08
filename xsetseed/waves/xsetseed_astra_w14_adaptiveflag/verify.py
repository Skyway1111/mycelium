"""Deterministic full-fiber and native component checks for research.cpp."""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from random import Random

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def archive(name, folder, filename):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / folder / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


w13 = archive("w13", "xsetseed_astra_w13_densetile", "audit.py")
lattice = archive("w3", "xsetseed_astra_w3_lll", "lattice.py")
mask, split = w13.mask, w13.split


def dual_grid(n, w, I):
    m = 1 << (n-w)
    a, b = (30*n+32)//64, (27*n+32)//64
    starts = [max(0, n-w-j*b) for j in (1, 2)]
    weights = [2*mask(n-a)] + [2*mask(n-j*b-t) for j,t in zip((1,2), starts)]
    coeff = [(I << t) % m for t in starts]
    rows = [[1,*coeff],[0,m,0],[0,0,m]]
    reduced = lattice.lll([[x*y for x,y in zip(row,weights)] for row in rows])
    grid = []
    for v in reduced:
        q = v[0]//weights[0]
        rad = sum(abs(x) for x in v)
        shift = (rad-1).bit_length()
        if q%m and shift <= n-w-2:
            grid.append((q%m,shift))
    return grid


def symmetric_matrix(n, width, singles, rng, interior=False):
    # Low left/right rows, a central hole in each half, paired top, reverse the rest.
    omitted = set(range(n//2, n//2+singles))
    start=min((28*n+32)//64,n//2-singles) if interior else 0
    lone=set(range(start,start+singles))
    assert not lone&omitted
    remaining = [i for i in range(n-width) if i not in omitted|lone]
    rows = [1 << i for i in sorted(lone)] + [1 << (n+i) for i in sorted(lone)]
    rows += [(1 << i) | (1 << (n+j)) for i,j in zip(remaining,reversed(remaining))]
    rows += [(1 << i) | (1 << (n+i)) for i in range(n-width,n)]
    if interior:
        b=(27*n+32)//64
        donor=[i for i in range(b,n-b) if i not in omitted|lone]
        for j,hole in enumerate(sorted(omitted)):
            if donor:
                for offset in (0,n):
                    rows=[r^(((r>>(offset+donor[j%len(donor)]))&1)<<(offset+hole)) for r in rows]
    assert len(rows)==n
    return [w13.lin(rows,c) for c in w13.basis(rng,n,n)]


def instance(n,k1,k2,g,rows,word):
    x,y=split(n,word)
    target=w13.syndrome(n,rows,x,y)
    return [n,k1,k2,g,target,*[v for row in rows for v in split(n,row)]]


def run(mode, data, audit=True):
    args=[str(HERE/".research"),mode]+(["audit"] if audit else [])
    p=subprocess.run(args,input=" ".join(map(str,data)),text=True,capture_output=True)
    if p.returncode:
        raise RuntimeError(f"{mode}, input {data[:5]}: {p.stderr}")
    return json.loads(p.stdout) if audit else sorted(map(int,p.stdout.split()))


def seed_pair(n,k1,k2,g,u):
    return w13.mix(n,k1,k2,u) | (w13.mix(n,k1,k2,u+g)<<n)


def stream_check(mode, data, n,k1,k2,g,rows):
    if n>14:
        return
    target=data[4]
    want=[u for u in range(1<<n) if w13.syndrome(n,rows,*split(n,seed_pair(n,k1,k2,g,u)))==target]
    assert run(mode, data, False)==want


def boundary_word(n,k1,k2,g,delta,rng):
    P=1<<n
    b=(27*n+32)//64
    def raw(v):
        y=k1*v%P
        return k2*(y^(y>>b))%P
    v=rng.getrandbits(n)
    return raw(v)|(raw(v+g+delta)<<n)


def quotient(n, variant, native=False, edge=None, interior=False):
    rng=Random(1434909 + 314*n + variant)
    width=max(1,(6*n+32)//64)
    singles=max(1,(2*n+32)//64) if variant%2 else 0
    w=max(width+1,(9*n+32)//64)
    if interior:
        width=0; singles=max(1,(2*n+32)//64)
        w=6 if native else max(1,(7*n+32)//64)
        rows=symmetric_matrix(n,0,singles,rng,True)
        b=(27*n+32)//64
        assert w13.rows_rank(n,rows,b,b)==2*b-w13.high_rank(n,rows,b,b)==0
    elif variant==3:
        # An asymmetric rank-deficiency example, chosen directly as a random full-row-rank matrix.
        rows=w13.basis(rng,2*n,n)
        w=min(w,6) if native else w
    else:
        rows=symmetric_matrix(n,width,singles,rng)
    k1,k2,g=w13.parameters(n,n+variant)
    if native:
        k1=(w13.K1,w13.HARD,w13.DENOM,w13.K1)[variant]
        k2=w13.K2
        g=(w13.STRIDE,mask(64),0,w13.STRIDE)[variant]
    I=pow(k1,-1,1<<n)
    grid=dual_grid(n,w,I)
    plant=(variant!=3) if native else (n+variant)%4!=1
    u=rng.getrandbits(n)
    word=seed_pair(n,k1,k2,g,u) if plant else rng.getrandbits(2*n)
    if edge is not None:
        plant=False
        word=boundary_word(n,k1,k2,g,edge,rng)
    data=instance(n,k1,k2,g,rows,word)+[w,int(not native),*split(n,word),len(grid),*[x for pair in grid for x in pair]]
    out=run("quotient",data)
    z=2*w-w13.high_rank(n,rows,w,w)
    assert out["z"]==z and (not plant or out["seeds"])
    if not native:
        assert out["pairs"]==out["oracle"]==1<<n
        stream_check("quotient",data,n,k1,k2,g,rows)
    else:
        assert out["pairs"]==out["left"]*out["right"]*(1<<z)
        assert out["raw_oracle"]==out["left"]*out["right"]*(1<<(2*w))
    return dict(suite="interior" if interior else "quotient",n=n,variant=variant,seeded=plant,cut=w,edge=edge,
                prefix_rows=w13.rows_rank(n,rows,(30*n+32)//128,(30*n+32)//128),**out)


def physical_chart(n,k,rng):
    while True:
        rows=w13.basis(rng,2*n,n)
        spaces=[w13.kernel(rows+[1 << (s*n+i) for i in range(n-k)],2*n) for s in (1,0)]
        if any(len(space)!=k for space in spaces) or len(w13.pivots(spaces[0]+spaces[1]))!=2*k:
            continue
        if all(len(w13.pivots((v>>(s*n))&mask(n-k) for v in space))==k for s,space in enumerate(spaces)):
            return rows,spaces


def flag(n, variant, native=False, halo=False, edge=None):
    rng=Random(14411400 + n*31 + variant + 3571*halo)
    a=(30*n+32)//64; r=a//4
    k=max(r,min(2*r,(10*n+32)//64))
    if native and variant in (3,4,5):
        k=11
    rows,axes=physical_chart(n,k,rng)
    ordinary=int(variant%4==2 or variant==5)
    if ordinary:
        # Both multipliers have asymptotic Hamming density 1/2.
        q,c,p=1,3,1 if variant==5 else 9
        e=n
    elif variant%4==0:
        q,c,p=1,-1,1
        e=n-max(k,(15*n+32)//64)
    elif variant%4==1:
        q,c,p=5,-3,7
        e=n-k
    else:
        q,c,p=1,1,1
        e=n-k
    P=1<<n
    I=(c*pow(q,-1,1<<e)) & mask(e)
    J=(p*pow(c,-1,1<<e)) & mask(e)
    I|=rng.getrandbits(n-e)<<e
    J|=rng.getrandbits(n-e)<<e
    k1,k2,g=pow(I,-1,P),pow(J,-1,P),w13.STRIDE&mask(n)
    if variant==3:
        k1=k2=(1<<(n-1))|1
        g=int("10"*(n//2)+(n%2)*"1",2)
    if variant==4:
        g=mask(n)
    if halo:
        k1,k2=(w13.K1,w13.K2) if not variant%2 else (w13.HARD,0xD7235FC54A16B923)
        k1&=mask(n); k2&=mask(n)
    plant=(n+variant)%4!=0 if not native else variant%2==0
    u=rng.getrandbits(n)
    word=seed_pair(n,k1,k2,g,u) if plant else rng.getrandbits(2*n)
    if edge is not None:
        plant=False
        word=boundary_word(n,k1,k2,g,edge,rng)
    origin=word^w13.lin(axes[0],rng.randrange(1<<k))^w13.lin(axes[1],rng.randrange(1<<k))
    basis=[v for space in axes for direction in space for v in split(n,direction)]
    data=instance(n,k1,k2,g,rows,origin)
    if halo:
        data += [k,*split(n,origin),*basis]
        out=run("halo",data)
        assert out["same"]>=out["matching"] and out["same"]>=out["interval"]>=out["seeds"]
        assert out["pairs"]==1<<(2*k)
    else:
        data += [k,int(not native),ordinary,e,q,c,p,*split(n,origin),*basis]
        out=run("flag",data)
        if not native:
            assert out["oracle"]==out["pairs"]==1<<n
            stream_check("flag",data,n,k1,k2,g,rows)
        else:
            assert out["pairs"]==1<<(2*k)
    assert not plant or out["seeds"]
    return dict(suite="halo" if halo else "ordinary" if ordinary else "periodic",n=n,variant=variant,
                k=k,seeded=plant,edge=edge,**out)


def slope(n,variant,native=False):
    rng=Random(1414992+n*312+variant)
    k=max(1,(10*n+32)//64)
    if variant==0:
        rows=symmetric_matrix(n,k,0,rng)
    elif native:
        rows=symmetric_matrix(n,k,2,rng)
    else:
        # All left outputs fixed by the equations, right half zero.
        rows=w13.basis(rng,n,n)
    e=n-k; q,c,p=3,5,7
    I=(c*pow(q,-1,1<<e)) & mask(e) | (rng.getrandbits(k)<<e)
    J=(p*pow(c,-1,1<<e)) & mask(e) | (rng.getrandbits(k)<<e)
    k1,k2,g=pow(I,-1,1<<n),pow(J,-1,1<<n),w13.STRIDE&mask(n)
    plant=(n%4!=1) if not native else True
    word=seed_pair(n,k1,k2,g,rng.getrandbits(n)) if plant else rng.getrandbits(2*n)
    data=instance(n,k1,k2,g,rows,word)+[k,int(not native),*split(n,word),0,e,q,c,p]
    out=run("slope",data)
    assert out["z"]==k and (not plant or out["seeds"])
    if not native:
        assert out["oracle"]==out["pairs"]==1<<n
        stream_check("slope",data,n,k1,k2,g,rows)
    return dict(suite="slope",n=n,variant=variant,k=k,seeded=plant,**out)


def guarded(n,variant,native=False,tall=False,fine=False):
    rng=Random(1471920 + 541*n + variant)
    r=((30*n+32)//64)//4
    k=min(2*r,max(r,((11 if variant%2 else 10)*n+32)//64))
    e=n-k if variant%3 else n-max(k,(14*n+32)//64)
    q,c=((1,-1),(5,3),(17,-5))[variant%3]
    if tall:
        e=n-k; q=1; c=(1<<max(1,(6*n+32)//64))|3
    cell_bits=max(r,(9*n+63)//64) if fine else r
    I=(c*pow(q,-1,1<<e)) & mask(e) | (rng.getrandbits(n-e)<<e)
    k1=pow(I,-1,1<<n)
    k2=(w13.K2 if variant%2 else 0xD7235FC54A16B923)&mask(n)
    g=(w13.STRIDE,mask(n),0xAAAAAAAAAAAAAAA9)[variant%3]&mask(n)
    rows,axes=physical_chart(n,k,rng)
    plant=(n+variant)%4!=1 if not native else variant%2==0
    word=seed_pair(n,k1,k2,g,rng.getrandbits(n)) if plant else rng.getrandbits(2*n)
    origin=word^w13.lin(axes[0],rng.randrange(1<<k))^w13.lin(axes[1],rng.randrange(1<<k))
    tail=[k,int(not native),e,cell_bits,q,c,*split(n,origin)]
    tail.extend(v for sp in axes for ax in sp for v in split(n,ax))
    data=instance(n,k1,k2,g,rows,origin)+tail
    out=run("guarded",data)
    if not native:
        assert out["oracle"]==out["pairs"]==1<<n
        stream_check("guarded",data,n,k1,k2,g,rows)
    else:
        assert out["pairs"]==1<<(2*k)
    assert not plant or out["seeds"]
    return dict(suite=("fine" if fine else "tall" if tall else "guarded"),n=n,k=k,variant=variant,cell_bits=cell_bits,seeded=plant,**out)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("suite",choices=["gate","quotient","interior","flag","slope","guarded","fine","halo","native","boundary"])
    args=ap.parse_args()
    def save(row):
        print(json.dumps(row,separators=(",",":")),flush=True)
    if args.suite=="gate":
        for v in (0,1,3): save(quotient(12,v))
        save(quotient(12,0,interior=True))
        for v in range(4): save(flag(12,v))
        save(flag(12,0,halo=True))
        for v in range(2): save(slope(12,v))
        save(guarded(12,1))
        save(guarded(12,0,tall=True,fine=True))
    elif args.suite=="native":
        for v in range(4): save(quotient(64,v,True))
        save(quotient(64,0,True,interior=True))
        for v in range(6): save(flag(64,v,True))
        for v in range(4): save(flag(64,v,True,True))
        for v in range(2): save(slope(64,v,True))
        for v in range(3): save(guarded(64,v,True))
        for choice in (False,True): save(guarded(64,0,True,True,choice))
    elif args.suite=="boundary":
        W=2*mask(34)
        for delta in (-W-1,-W,W,W+1):
            save(quotient(64,0,True,delta))
            save(flag(64,0,True,edge=delta))
    else:
        for n in range(12,25):
            if args.suite=="quotient":
                for v in range(2): save(quotient(n,v))
            elif args.suite=="interior":
                save(quotient(n,0,interior=True))
            elif args.suite=="fine":
                save(guarded(n,0,tall=True,fine=True))
            elif args.suite=="guarded":
                save(guarded(n,n%3))
            elif args.suite=="slope":
                save(slope(n,n%2))
            elif args.suite=="flag":
                for v in (n%2,2): save(flag(n,v))
            else:
                for v in range(2): save(flag(n,v,halo=True))


if __name__=="__main__":
    main()
