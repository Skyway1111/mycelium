#!/usr/bin/env python3
"""Test inverse-parameterized rectangle separability with full rank densely coupled halves."""
import json
import random
import numpy as np
from math_probe import Mixer, SEED, U, rank
from rank_solve import independent, table, apply

def probe(n):
    m=Mixer(n); pr=random.Random(SEED+n); g=np.random.default_rng(SEED+n)
    out=[]
    a=n//2; mask=(1<<a)-1
    for trial in range(4):
        B=independent(pr,n,n); t=pr.getrandbits(n); tb=table(B)
        def diff(x): return (m.inv(x)-m.inv(apply(tb,x)^t))&m.m
        base=pr.getrandbits(n); l0=base&mask; h0=base^l0
        lo=g.bit_generator.random_raw(1024)&mask
        hi=g.bit_generator.random_raw(1024)&(m.m^mask)
        z,p,q,r=[diff(x) for x in (lo|hi,lo|h0,hi|l0,np.array([base],dtype=U))]
        dx=z^p^q^r; di=(z-p-q+r)&m.m
        support=[]
        for bit in range(n):
            x=g.bit_generator.random_raw(1024)&m.m
            support.append(int(np.bitwise_or.reduce(diff(x)^diff(x^(1<<bit)))))
        out.append({'xor_mixed_rank':rank(map(int,dx)),'odd_mixed_Zmod_count':int((di&1).sum()),
                    'LSB_essential_variables_witnessed':sum(s&1 for s in support)})
    return {'n':n,'trials':out}


if __name__=='__main__':print(json.dumps([probe(n) for n in [16,24,32,64]],indent=2))

