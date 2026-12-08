#!/usr/bin/env python3
"""Deterministic experiments for folded xSetSeed. Requires Python 3 and NumPy 2."""
import argparse
import json
import math
import random
from collections import Counter, defaultdict
import numpy as np

K1, K2 = 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
G = 0x9E3779B97F4A7C15
U = np.uint64
SEED = 61354019


class Mixer:
    def __init__(self, n):
        self.n = n
        self.m = (1 << n) - 1
        self.a, self.b = max(1, (30*n+32)//64), max(1, (27*n+32)//64)
        self.k1, self.k2, self.g = [U(k & self.m) for k in (K1,K2,G)]
        self.i1, self.i2 = [U(pow(k,-1,1<<n)) for k in (K1,K2)]

    def unshift(self, x, d):
        while d < self.n:
            x = x ^ (x >> d)
            d *= 2
        return x

    def first(self,u):
        return ((u ^ (u >> self.a)) * self.k1) & self.m

    def mix(self,u):
        y = self.first(u)
        return ((y ^ (y >> self.b)) * self.k2) & self.m

    def inv(self,x):
        w = (self.i2*x) & self.m
        v = (self.i1*self.unshift(w,self.b)) & self.m
        return self.unshift(v,self.a)

    def add(self,u):
        return (u + self.g) & self.m


def rank(vals):
    basis = {}
    for v in vals:
        while v:
            p = v.bit_length()-1
            if p not in basis:
                basis[p] = v
                break
            v ^= basis[p]
    return len(basis)


def fwht(a):
    a = a.astype(np.int32)
    n = a.size.bit_length()-1
    for i in range(n):
        h=1<<i
        z=a.reshape(-1,2,h)
        l=z[:,0].copy()
        z[:,0]+=z[:,1]
        z[:,1]=l-z[:,1]
    return a


def anf(y, x):
    n = x.size.bit_length()-1
    co = y.copy()
    for b in range(n):
        z=co.reshape(-1,2,1<<b)
        z[:,1]^=z[:,0]
    deg=np.bitwise_count(x)
    return [int(deg[((co>>i)&1)!=0].max(initial=0)) for i in range(n)]


def parity(x):
    return np.bitwise_count(x)&1


def exact(n):
    m=Mixer(n)
    x=np.arange(1<<n,dtype=U)
    l=m.mix(x); h=m.mix(m.add(x))
    assert np.array_equal(m.inv(l),x)
    rng=random.Random(SEED+n)
    outs={'mix':l,'inv':m.inv(x),'pair_xor':l^h}
    data={'n':n,'shifts':[m.a,m.b], 'degree':{k:anf(v,x) for k,v in outs.items()}}
    for j in range(max(0,n-m.a-m.b)):
        assert data['degree']['pair_xor'][j]==m.a+m.b+j
    drows={}
    alphas=range(1,1<<n) if n<=8 else [1,1<<(n-1),(1<<(n-1))^1]+[rng.randrange(1,1<<n) for _ in range(5)]
    for a in alphas:
        dl=l^l[x^a]; dh=h^h[x^a]
        def mx(v):
            return int(np.unique(v,return_counts=True)[1].max())
        drows[a]=[mx(dl),mx(dl^dh),mx((dl<<n)|dh)]
    if n<=8:
        data['all_nonzero_DDT_max']=list(map(max,zip(*drows.values())))
    else:
        data['DDT_rows_L_XOR_LH']=drows
    data['add_G_xor_output_DDT_max']=int(np.unique(l^h,return_counts=True)[1].max())
    masks=range(1,1<<n) if n<=8 else [1,1<<(n-1)]+[rng.randrange(1,1<<n) for _ in range(4)]
    lat={}
    for k,y in {'mix':l,'pair_xor':l^h}.items():
        rr=[]
        for mask in masks:
            sign=1-2*parity(y&mask).astype(np.int32)
            rr.append(int(np.abs(fwht(sign)[1:]).max()))
        lat[k]=max(rr) if n<=8 else rr
    # A paired mask is independent on left and right.
    pm=[]
    for _ in range(4):
        a,b=rng.randrange(1,1<<n),rng.randrange(1,1<<n)
        signs=1-2*(parity(l&a)^parity(h&b)).astype(np.int32)
        pm.append(int(np.abs(fwht(signs)[1:]).max()))
    data['max_nonzero_input_abs_Walsh']=lat
    data['random_paired_mask_Walsh_maxima']=pm
    return data


def full():
    n=64; m=Mixer(n); rng=np.random.default_rng(SEED); size=1<<18
    rnd=lambda size:rng.bit_generator.random_raw(size)
    u=rnd(size); l=m.mix(u); h=m.mix(m.add(u))
    assert np.array_equal(m.inv(l),u)
    # Every observed flip is a certificate of essential support.
    deps={}
    for ty,fun in [('mix',m.mix),('inv',m.inv),('pair_xor',lambda x:m.mix(x)^m.mix(m.add(x)))]:
        uu=u[:8192]; y=fun(uu)
        supports=[0]*64
        for i in range(64):
            flips=int(np.bitwise_or.reduce(y^fun(uu^(U(1)<<i))))
            for j in range(64):
                if flips>>j&1: supports[j]|=1<<i
        deps[ty]=[hex(p) for p in supports]
    for j in range(64):
        p=min(64,j+28)
        low=(1<<p)-1
        assert int(deps['mix'][j],16)==(low|(low<<30))&m.m
        assert int(deps['inv'][j],16)==m.m
        assert int(deps['pair_xor'][j],16)==(1<<min(64,j+57))-1
    walsh=[]
    for maski in range(16):
        a,b,c=map(int,rnd(3))
        signs=1-2*(parity(u&a)^parity(l&b)^parity(h&c)).astype(np.int32)
        walsh.append(int(signs.sum()))
    diffs={}
    for a in [1,1<<63,1<<30,0x1122334455667788]:
        lu=m.mix(u^a);hu=m.mix(m.add(u^a))
        dl,dh=l^lu,h^hu
        counts=np.unique(np.rec.fromarrays([dl,dh]),return_counts=True)[1]
        diffs[hex(a)]={'max_pair_count':int(counts.max()),'unique_pair':len(counts),
                       'max_L_count':int(np.unique(dl,return_counts=True)[1].max()),
                       'mean_popcounts':[float(np.bitwise_count(z).mean()) for z in [dl,dh,dl^dh]]}
    rotations={}
    for a in [1,13,32]:
        rot=lambda x:(x<<a)|(x>>(64-a))
        rl=m.mix(rot(u))^rot(l);rh=m.mix(m.add(rot(u)))^rot(h)
        rotations[a]={'exact_L':int((rl==0).sum()),'exact_pair':int(((rl|rh)==0).sum()),
                      'mean_L_dist':float(np.bitwise_count(rl).mean())}
    cubes={}
    for degree in [8,12,16]:
        exact_witness={'mix':0,'inv':0,'pair_xor':0}
        idx=np.arange(1<<degree,dtype=U)
        for _ in range(12):
            bits=rng.choice(64,degree,replace=False)
            mask=sum(1<<int(b) for b in bits)
            xx=np.full(len(idx),int(rnd(1)[0]) &(m.m^mask),dtype=U)
            for j,b in enumerate(bits): xx|=((idx>>j)&1)<<int(b)
            for k,y in [('mix',m.mix(xx)),('inv',m.inv(xx)),('pair_xor',m.mix(xx)^m.mix(m.add(xx)))]:
                exact_witness[k]|=int(np.bitwise_xor.reduce(y))
        cubes[degree]={k:hex(v) for k,v in exact_witness.items()}
    return {'size':size,'support_witness_masks':deps,'signed_Walsh_counts':walsh,'differentials':diffs,
            'rotations':rotations,'affine_cube_degree_witnesses':cubes}


def rectangle(n,split=None):
    m=Mixer(n); rng=np.random.default_rng(SEED+n)
    a=m.a; i=a//2 if split is None else split; j=a-i; g=int(m.g)
    # Fix the highest bit of each subword so both carries, into i and a, are constant.
    ilo=(g&((1<<i)-1))>(1<<(i-1)); carry_i=int(ilo)
    jlo=(((g>>i)&((1<<j)-1))+carry_i)>(1<<(j-1))
    fits=lambda z,w,hi:(z & ((1<<(w-1))-1))+(int(hi)<<(w-1))
    rows=[]
    for trial in range(4):
        base=(int(rng.bit_generator.random_raw())&m.m)>>a<<a
        if n<=32:
            ii,jj=np.meshgrid(np.arange(1<<(i-1),dtype=U),np.arange(1<<(j-1),dtype=U),indexing='ij')
            ii,jj=ii.ravel(),jj.ravel()
        else:
            ii,jj=rng.integers(0,1<<(i-1),1024,dtype=U),rng.integers(0,1<<(j-1),1024,dtype=U)
        ii,jj=fits(ii,i,ilo),fits(jj,j,jlo)
        l0,h0=fits(0,i,ilo),fits(0,j,jlo)
        xx=[base|ii|(jj<<i),base|l0|(jj<<i),base|ii|(h0<<i),np.full(len(ii),base|l0|(h0<<i),dtype=U)]
        def delta(fun,op):
            z,p,q,r=map(fun,xx)
            if op=='xor':return z^p^q^r
            return (z-p-q+r)&m.m
        orig=[m.first,lambda x:m.first(m.add(x))]
        mixed=[m.mix,lambda x:m.mix(m.add(x))]
        dl,dh=[delta(fn,'xor') for fn in mixed]
        rr=rank((int(l)<<n)|int(h) for l,h in zip(dl,dh))
        rows.append({'base':hex(base),'rectangles':len(ii),'pair_xor_rank':rr,
                     'round1_nonzero_add_rect':[int(np.count_nonzero(delta(fn,'add'))) for fn in orig],
                     'round2_nonzero_add_rect':[int(np.count_nonzero(delta(fn,'add'))) for fn in mixed]})
    return {'n':n,'parts':[i,j],'trials':rows}


def carry():
    dp={(0,0):1}
    for i in range(63):
        g=G>>i&1; nd=defaultdict(int)
        for (c,k),ways in dp.items():
            if g==c: nd[c,k]+=ways
            else:
                nd[0,k+1]+=ways;nd[1,k+1]+=ways
        dp=nd
    ct=Counter()
    for (c,k),ways in dp.items():ct[k]+=ways
    total=sum(v*(1<<(64-k)) for k,v in ct.items())
    assert total==1<<64
    ans={}
    for rate in [0.5,0.9,0.99,0.999,1.0]:
        need=(rate.as_integer_ratio()[0]*total+rate.as_integer_ratio()[1]-1)//rate.as_integer_ratio()[1]
        got=uses=0
        for k,ways in sorted(ct.items()):
            weight=1<<(64-k)
            take=min(ways,(need-got+weight-1)//weight)
            got+=take*weight;uses+=take
            if got>=need:break
        ans[rate]=uses
    return {'patterns':sum(ct.values()),'min_max_num_free_carry_decisions':[min(ct),max(ct)],
            'entropy':sum(k*ways/(1<<k) for k,ways in ct.items()),
            'min_patterns_for_mass':ans,'histogram':ct}


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('test',choices=['exact','full','rectangle','carry'])
    ap.add_argument('widths',type=int,nargs='*')
    args=ap.parse_args()
    if args.test=='exact': result=[exact(n) for n in args.widths]
    elif args.test=='rectangle': result=[rectangle(n) for n in args.widths]
    elif args.test=='full':result=full()
    else:result=carry()
    print(json.dumps(result,indent=2))

