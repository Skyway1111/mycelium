#!/usr/bin/env python3
"""Affine-hull certificates, prefix row dimensions, structured xoroshiro blocks, and differential partitions."""
import json
import math
import random
from collections import Counter
import numpy as np
from math_probe import Mixer, U, rank, SEED, G
from rank_solve import basis,apply,table


def hull(n,levels,tries=12):
    m=Mixer(n);rng=np.random.default_rng(SEED+n+1221)
    col=[int(v)&m.m for v in rng.bit_generator.random_raw(2*n)]
    assert rank(col)==n
    tab=[table(col[:n]),table(col[n:])]
    result={}
    for d in levels:
        h=1<<(n-d)
        low=(1<<d)-1
        freq={}
        for mode in ['u_low','u_high','v_low','y1_low','y1_high','xH_low','y1_low_and_u_high']:
            ranks=[];proj=[]
            for k in range(tries):
                fixed=int(rng.bit_generator.random_raw())&low
                x=np.arange(h,dtype=U)
                yl=(x<<d)|fixed; yh=(fixed<<(n-d))|x
                if mode=='u_low':u=yl
                elif mode=='u_high':u=yh
                elif mode=='v_low':u=m.unshift(yl,m.a)
                elif mode in ['y1_low','y1_high']:u=m.unshift(((yl if mode=='y1_low' else yh)*m.i1)&m.m,m.a)
                elif mode=='xH_low':u=(m.inv(yl)-m.g)&m.m
                else:
                    # A bijective slice fixing e low bits of y1 and d-e high bits of u.
                    e=d//2; em=(1<<e)-1
                    ut=((fixed>>e)<<(n-d+e))|(x<<e)
                    v=(((ut^(ut>>m.a)) & (m.m^em)) | ((int(m.i1)*(fixed&em))&em))
                    u=m.unshift(v,m.a)
                    assert np.all((m.first(u)&em)==(fixed&em)) and np.all((u>>(n-d+e))==(fixed>>e))
                l=m.mix(u);r=m.mix(m.add(u))
                l^=l[0];r^=r[0]
                rr=rank((int(a)<<n)|int(b) for a,b in zip(l,r))
                pp=rank(map(int,apply(tab[0],l)^apply(tab[1],r)))
                ranks.append(rr);proj.append(pp)
            freq[mode]={'lifted_rank':[min(ranks),float(np.median(ranks)),max(ranks)],
                        'projected_rank':[min(proj),float(np.median(proj)),max(proj)],
                        'projected_nullities':dict(Counter(n-r for r in proj))}
        result[d]=freq
    return result


def supports(n):
    rng=random.Random(SEED+19)
    res={d:[] for d in range(53,62)}
    for trial in range(256):
        col=[rng.getrandbits(n) for i in range(2*n)]
        assert rank(col)==n
        for d in res:
            p=max(0,d-27)
            res[d].append(n-rank(col[p:n]+col[n+p:]))
    return {d:dict(Counter(v)) for d,v in res.items()}


def rotation_ranks():
    n=64;mask=(1<<n)-1
    rot=lambda x,s:((x<<s)|(x>>(n-s)))&mask
    def transition(l,h):
        j=l^h
        return rot(l,49)^j^((j<<21)&mask),rot(j,28)
    l=[1<<i for i in range(n)]+[0]*n
    h=[0]*n+[1<<i for i in range(n)]
    out={}
    for step in range(13):
        out[step]={}
        for nm,word in [('state_lo',l),('state_hi',h)]:
            rr=rank(word)
            rl=rank(word[:n]);rh=rank(word[n:])
            out[step][nm]=[rl,rh,rr,n-rr+min(rl,rh)]
        l,h=map(list,zip(*(transition(a,b) for a,b in zip(l,h))))
    return out


def differential(n):
    m=Mixer(n);xx=np.arange(1<<n,dtype=U);hh=m.add(xx)
    l1=m.first(xx);h1=m.first(hh)
    delta=xx^hh
    y=m.mix(xx)^m.mix(hh)
    def groups(vals):
        uniq,c=np.unique(vals,return_counts=True)
        probs=c/(1<<n)
        return {'distinct':len(uniq),'max_count':int(c.max()),'entropy':-float((probs*np.log2(probs)).sum())}
    return {'n':n,'raw_difference':groups(delta),'out_difference':groups(y),
            'raw_and_round1_XOR':groups((delta<<n)|(l1^h1)),
            'round1_Zmod_difference':groups((h1-l1)&m.m),
            'raw_and_round1_Zmod_difference':groups((delta<<n)|((h1-l1)&m.m)),
            'raw_and_out_difference':groups((delta<<n)|y)}


if __name__=='__main__':
    result={'full_rank_matrices':supports(64),'xoroshiro_ranks':rotation_ranks(),
            'hulls_64':hull(64,[52,55,56,57,58,59]),
            'hulls_20':hull(20,[14,15,16]), 'differential':[differential(n) for n in [12,16,20]]}
    print(json.dumps(result,indent=2))

