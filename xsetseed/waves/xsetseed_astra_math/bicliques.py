#!/usr/bin/env python3
"""Count independent XOR-differential rectangles across the low chunk split."""
import json
import numpy as np
from math_probe import Mixer, U, SEED

def measure(n):
    m=Mixer(n);rng=np.random.default_rng(SEED+n)
    if n<=16:u=np.arange(1<<n,dtype=U)
    else:u=rng.bit_generator.random_raw(1<<14)&m.m
    bits=m.a; half=bits//2
    def pair(x):return m.mix(x),m.mix(m.add(x))
    l,h=pair(u)
    first=[pair(u^(1<<i)) for i in range(bits)]
    zL=zP=total=0;best=(-1,0,0)
    for i in range(half):
        for j in range(half,bits):
            p,q=pair(u^(1<<i)^(1<<j))
            dl=l^first[i][0]^first[j][0]^p
            dh=h^first[i][1]^first[j][1]^q
            one=int(np.count_nonzero(dl==0))
            both=int(np.count_nonzero((dl|dh)==0))
            total+=len(u);zL+=one;zP+=both
            if both>best[0]:best=(both,i,j)
    return {'n':n,'bases':len(u),'pairs':half*(bits-half),'oriented_trials':total,
            'zero_L':zL,'zero_both':zP,'best_pair_count_i_j':best}

if __name__=='__main__':print(json.dumps([measure(n) for n in (16,24,32,64)],indent=2))

