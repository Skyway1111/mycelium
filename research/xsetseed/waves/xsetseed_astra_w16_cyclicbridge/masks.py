"""Projected sparse circuits, two opposite lookups, and direct whole-word oracles."""
import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "xsetseed_astra_w15_crossjoin"))
from certify import bits, flats, mask, mix, near, subs, undo

def compress(x, positions):
    result = x * 0
    for j, p in enumerate(positions):
        result |= ((x >> p) & 1) << j
    return result

def compose(A, B):
    return {x: set.union(*(B[y] for y in ys)) if ys else set() for x, ys in A.items()}

def transpose(A, domain):
    B = {y: set() for y in domain}
    for x, ys in A.items():
        for y in ys:
            B[y].add(x)
    return B

def runs(S):
    while S:
        unit = S & -S
        p = unit.bit_length()-1
        length = ((S+unit) & ~S).bit_length()-1-p
        yield p, length
        S ^= mask(length) << p

def tags(n, a, b, taps, reciprocal, G, T, k):
    """Only states on T are stored. Each missing-run carry and incoming bit is guessed."""
    full = mask(n)
    words = list(subs(T))
    def shift(h):
        extra = ((T << h) & full) & ~T
        return {x: {((x | u) ^ ((x | u) >> h)) & T for u in subs(extra)} for x in words}
    extra = 0
    for h in taps:
        extra |= (T >> h) & ~T
    coeff = sum(v << j for j,v in taps.items())
    mult = {x: set() for x in words}
    for x in words:
        for ext in subs(extra):
            source = x | ext
            ys = {0}
            for p,w in runs(T):
                # Contributions inside this run, before its (independently guessed) carry.
                total = sum(v * (((source << h) >> p) & mask(w)) for h,v in taps.items())
                neg=sum(min(0,v)*((1<<p)-(1<<h)) for h,v in taps.items() if h<p)
                pos=sum(max(0,v)*((1<<p)-(1<<h)) for h,v in taps.items() if h<p)
                cs=range(neg//(1<<p),pos//(1<<p)+1)
                ys = {y | (((total+c)&mask(w)) << p) for y in ys for c in cs}
            mult[x].update(ys)
    assert all((coeff*x & T) in mult[x] for x in words)
    if reciprocal:
        mult = transpose(mult, words)
    pre = compose(compose(shift(a),mult),shift(b))
    add = {}
    for x in words:
        ys = {0}
        for p,w in runs(T):
            cs = (0,1) if p else (0,)
            ys = {y | ((((x>>p)+(G>>p)+c)&mask(w))<<p) for y in ys for c in cs}
        add[x] = ys
    edges = compose(compose(transpose(pre,words),add),pre)
    low = list(bits(T & mask(n-k)))
    size = 1 << len(low)
    table = np.zeros((size,size),dtype=np.bool_)
    for x,ys in edges.items():
        i = compress(x,low)
        for y in ys:
            table[i,compress(y,low)] = True
    return low,table

def test_masks(n, high_taps=False):
    rnd = Random(617100+n)
    a,b=(30*n+32)//64,(27*n+32)//64
    k=n//3 if n<64 else 10
    allmask=mask(n)
    # A dense interval and its shift copies exercise both clipping and reset carries.
    width=2
    core=mask(width)
    T=(core | (core<<b) | (core<<(2*b))) & allmask
    off=next(i for i in range(2,n) if ((T<<i)&allmask)&T==0)
    U=(T<<off)&allmask
    if n==64: T,U=7|(7<<27), (7<<7)|(7<<34)
    sparse={0:1,b:-1,min(n-1,2*b):1}
    if high_taps:
        k=max(1,n//8)
        if n==64: k=10
        start=n-b
        width=max(1,min(5,(n-k-start)//2))
        T,U=mask(width)<<start,mask(width)<<(start+width)
        sparse={0:1,n-3:-1,n-1:1}
    walk = list(bits(T|U))
    coefficient=sum(v<<j for j,v in sparse.items()) & allmask
    recip=n%2==0
    k1=pow(coefficient,-1,1<<n) if recip else coefficient
    k2=rnd.getrandbits(n)|1
    g=rnd.getrandbits(n)
    j2=pow(k2,-1,1<<n)
    low,t=tags(n,a,b,sparse,recip,g,T,k)
    high,v=tags(n,a,b,sparse,recip,g,U,k)
    assert not (T&U) and walk
    def f(z): return mix(z,k1,k2,n,a,b)
    def swap(x):
        diff=(x^(x>>(n-k))) & mask(k)
        return x^diff^(diff<<(n-k))
    seed=rnd.getrandbits(n)
    target=f(seed)^swap(f(seed+g))
    def accept(x,y):
        l=(x*j2)&allmask
        r=(y*j2)&allmask
        return t[compress(l,low),compress(r,low)] & v[compress(l,high),compress(r,high)]
    # Independent left-seed oracle, full small words; native uses a full physical tile.
    reference=set()
    if n!=64:
        for start in range(0,1<<n,1<<17):
            z=np.arange(start,min(start+(1<<17),1<<n),dtype=np.uint64)
            x,y=f(z),f((z+g)&allmask)
            assert np.all(accept(x,y))
            valid=(x^swap(y))==target
            reference.update(map(int,z[valid]))
        found=set();passed=0
        for start in range(0,1<<n,1<<17):
            y=np.arange(start,min(start+(1<<17),1<<n),dtype=np.uint64)
            x=target^swap(y)
            ok=accept(x,y)
            x,y=x[ok],y[ok]; passed+=len(x)
            prod=(j2*x)&allmask
            yy=prod^(prod>>b)^(prod>>(2*b))
            vu=(pow(k1,-1,1<<n)*yy)&allmask
            u=vu^(vu>>a)^(vu>>(2*a))
            found.update(map(int,u[f((u+g)&allmask)==y]))
        assert reference==found and seed in found
        return n,len(low),len(high),int(t.sum()),int(v.sum()),1<<n,passed,len(found)
    # Hash left records under the predicted T tag, right records under the predicted U tag.
    baseL,baseH=f(seed),f(seed+g)
    L=[baseL^x for x in flats(n,k,rnd)]
    H=[baseH^x for x in flats(n,k,rnd)]
    table=defaultdict(list)
    for i,x in enumerate(L):
        w=x*j2&allmask
        for pred in np.flatnonzero(t[compress(w,low)]):
            table[int(pred),compress(w,high)].append(i)
    proposed=set()
    for j,y in enumerate(H):
        w=y*j2&allmask
        for pred in np.flatnonzero(v[:,compress(w,high)]):
            proposed.update((i,j) for i in table[compress(w,low),int(pred)])
    found=set()
    for i,x0 in enumerate(L):
        jj=np.arange(len(H),dtype=np.uint64)
        x=x0^(jj<<(n-k))
        y=np.asarray(H,dtype=np.uint64)^np.uint64(i<<(n-k))
        yy=(j2*x)&allmask
        yy=yy^(yy>>b)^(yy>>(2*b))
        vu=(pow(k1,-1,1<<n)*yy)&allmask
        u=vu^(vu>>a)^(vu>>(2*a))
        true=f((u+g)&allmask)==y
        ref={int(z) for z in jj[true]}
        accepted={int(z) for z in jj[accept(x,y)]}
        assert accepted=={int(z) for z in jj if (i,int(z)) in proposed}
        assert ref<=accepted
        reference.update((i,j) for j in ref)
        found.update((i,j) for j in accepted.intersection(ref))
    assert found==reference and (0,0) in found
    return n,len(low),len(high),int(t.sum()),int(v.sum()),len(L)*len(H),len(proposed),len(found)

def unequal_multiplier(n):
    """Enumerate one circuit relation in both directions with different hole masks."""
    a,b=(30*n+32)//64,(27*n+32)//64
    full=mask(n); taps={0:-1,1:1,b:1}
    T=(1<<1)|(1<<(b+1)); U=T
    for j in taps: U|=(T<<j)&full
    coeff=sum(v<<j for j,v in taps.items())
    def visit(known,reverse):
        outs=set()
        for gap in (subs(U&~T) if reverse else (0,)):
            entries={(gap if reverse else known,0)}
            for p,w in runs(full^U):
                neg=sum(min(0,v)*((1<<p)-(1<<h)) for h,v in taps.items() if h<p)
                pos=sum(max(0,v)*((1<<p)-(1<<h)) for h,v in taps.items() if h<p)
                cs=range(neg//(1<<p),pos//(1<<p)+1)
                nxt=set(); wm=mask(w); inverse=pow(coeff,-1,1<<w)
                for x,y in entries:
                    off=sum(v*(((x<<h)>>p)&wm) for h,v in taps.items())
                    for c in cs:
                        if reverse:
                            digit=(((known>>p)-off-c)*inverse)&wm
                            nxt.add((x|(digit<<p),y))
                        else:
                            nxt.add((x,y|(((off+c)&wm)<<p)))
                entries=nxt
            outs.update(x if reverse else y for x,y in entries)
        return outs
    return T,U,coeff,lru_cache(maxsize=None)(visit)

def asymmetric(n, rnd):
    full=mask(n)
    T,U,coeff,visit=unequal_multiplier(n)
    edges=restored=0
    for _ in range(3):
        base=rnd.getrandbits(n)&~T
        out=visit(base,False)
        for v in subs(T):
            assert ((coeff*(base|v))&full&~U) in out
            restored+=1
        for y in sorted(out)[::max(1,len(out)//3)]:
            assert base in visit(y,True)
            edges+=1
    return restored,edges

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('widths',nargs='*',type=int)
    ns=ap.parse_args().widths or [*range(12,25),64]
    print('n,left_tag,right_tag,left_edges,right_edges,oracle_points,proposals,answers,asym_completions,reverse_edges',flush=True)
    for n in ns:
        for high in ((False,True) if n==64 else (n%2==1,)):
            print(*test_masks(n,high),*asymmetric(n,Random(n+1616)),sep=',',flush=True)
