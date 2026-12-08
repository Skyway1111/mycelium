#!/usr/bin/env python3
"""Exact affine projection and enumerator. In memory columns use LSB-first syndrome integers."""
import argparse
import json
import random
import time
import numpy as np
from math_probe import Mixer, U, SEED, rank

CS = 0x6A09E667F3BCC909


def basis(columns):
    pivots={}
    relations=[]
    for j,c in enumerate(columns):
        v=c; tag=1<<j
        while v:
            p=v.bit_length()-1
            if p not in pivots:
                pivots[p]=(v,tag)
                break
            b,t=pivots[p]; v^=b; tag^=t
        if not v: relations.append(tag)
    return pivots,relations


def reduce(v,pivots):
    code=0
    for p in sorted(pivots,reverse=True):
        if v>>p&1:
            z,w=pivots[p]; v^=z; code^=w
    return v,code


def table(vectors):
    q=[]
    for a in range(0,len(vectors),8):
        block=vectors[a:a+8]
        t=[0]
        for v in block:t.extend([x^v for x in t])
        q.append(np.array(t,dtype=U))
    return q


def apply(q,x):
    ans=np.zeros_like(x)
    for i,t in enumerate(q): ans^=t[(x>>(8*i))&(len(t)-1)]
    return ans


def design(L,H,t):
    # Choose the branch with fewer admissible full outputs.
    if rank(H)<=rank(L): known,other=L,H; side='L'
    else: known,other=H,L; side='H'
    p,_=basis(other)
    co=[reduce(v,p)[0] for v in known]
    tar=reduce(t,p)[0]
    eq,free=basis(co)
    residual,start=reduce(tar,eq)
    return (side,start,free) if residual==0 else None


def solve(n,L,H,t):
    """Yield all original seeds, checking the exact folded model."""
    proj=design(L,H,t)
    if proj is None:return
    side,start,free=proj
    m=Mixer(n); tl,th,dirs=table(L),table(H),table(free)
    size=1<<len(free)
    for base in range(0,size,1<<16):
        idx=np.arange(min(1<<16,size-base),dtype=U)+U(base)
        fixed=apply(dirs,idx)^start
        arg=m.inv(fixed)
        if side=='L':
            u=arg; left=fixed; right=m.mix(m.add(u))
        else:
            u=(arg-m.g)&m.m; left=m.mix(u); right=fixed
        ok=(apply(tl,left)^apply(th,right))==t
        yield from map(int,u[ok]^(CS&m.m))


def raw64(rows):
    """Convert the official two MSB-first blocks, folding the final right shift."""
    if len(rows)!=128:raise ValueError("128 packed syndrome columns required")
    def fold(msb):
        lsb=list(reversed(msb))
        return [v^(lsb[i-31] if i>=31 else 0) for i,v in enumerate(lsb)]
    return fold(rows[:64]),fold(rows[64:])


def brute(n,L,H,t):
    m=Mixer(n);tl,th=table(L),table(H)
    for start in range(0,1<<n,1<<16):
        x=np.arange(start,min(1<<n,start+(1<<16)),dtype=U)
        ok=(apply(tl,m.mix(x))^apply(th,m.mix(m.add(x))))==t
        yield from map(int,x[ok]^(CS&m.m))


def independent(rng,n,k):
    cols=[]
    while len(cols)<k:
        z=rng.getrandbits(n)
        if rank(cols+[z])>len(cols):cols.append(z)
    return cols


def demo(n,h,do_brute):
    m=Mixer(n);rng=random.Random(SEED+n+h)
    L=independent(rng,n,n)
    hbase=independent(rng,n,h)
    H=hbase+[rng.getrandbits(h) for _ in range(n-h)]
    for i in range(h,n):
        code=H[i];H[i]=0
        for j,z in enumerate(hbase):
            if code>>j&1:H[i]^=z
    rng.shuffle(H)
    u=rng.getrandbits(n)
    ux=np.array([u],dtype=U)
    t=int((apply(table(L),m.mix(ux))^apply(table(H),m.mix(m.add(ux))))[0])
    st=time.perf_counter();ans=sorted(solve(n,L,H,t));secs=time.perf_counter()-st
    assert (u^(CS&m.m)) in ans
    side,start,free=design(L,H,t)
    out={'n':n,'rank_L':rank(L),'rank_H':rank(H),'rank_M':rank(L+H),'target':hex(t),
         'side':side,'candidate_count':1<<len(free),'all_seeds':[hex(s) for s in ans],
         'seconds_projected':secs}
    if do_brute:
        st=time.perf_counter();oracle=sorted(brute(n,L,H,t));bt=time.perf_counter()-st
        assert oracle==ans
        out.update(seconds_brute=bt,speed_ratio=bt/secs)
    return out


def check():
    rng=random.Random(SEED)
    for n in [8,12]:
        for i in range(15):
            L=[rng.getrandbits(n) for _ in range(n)];H=[rng.getrandbits(n) for _ in range(n)]
            if i%3==0: L=L[:2]*(n//2)
            if i%3==1: H=[0]*n
            if i==5:L=H=[0]*n
            for t in [0,rng.getrandbits(n)]:
                assert sorted(solve(n,L,H,t))==sorted(brute(n,L,H,t))
    L=[rng.getrandbits(64) for _ in range(64)];H=[rng.getrandbits(64) for _ in range(64)]
    FL,FH=raw64(L[::-1]+H[::-1]); x=np.array([rng.getrandbits(64) for _ in range(16)],dtype=U)
    for before,after in [(L,FL),(H,FH)]:
        assert np.array_equal(apply(table(before),x^(x>>31)),apply(table(after),x))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--quick',action='store_true')
    p.add_argument('--matrix',help='JSON with 128 MSB-first packed columns and a target, integers or hex strings')
    args=p.parse_args()
    if args.matrix:
        with open(args.matrix) as f: data=json.load(f)
        def word(v):
            v=int(v,0) if isinstance(v,str) else v
            if not isinstance(v,int) or not 0<=v<1<<64: raise ValueError('unsigned 64-bit word required')
            return v
        L,H=raw64([word(v) for v in data['columns']])
        for seed in solve(64,L,H,word(data['target'])): print(f'0x{seed:016x}')
        raise SystemExit(0)
    check()
    print(json.dumps([demo(n,h,b) for n,h,b in ([(12,4,True)] if args.quick else [(16,6,True),(20,8,True),(24,10,True),(64,14,False)])],indent=2))

