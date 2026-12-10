"""Comparison kernels from mixtures of exact binary and four-letter inequalities."""
import numpy as np
from graph import relation,digit
import dual_fit as fit
from functools import cache


def mix(L,mode):
    n=1<<L;words=np.arange(n); eye=words;gray=words^(words>>1)
    bins=[fit.groups_for(L,j,2) for j in (0,1)]
    if mode<3:spec=[(bins[k],eye) for k in ((mode,) if mode<2 else (0,1))]
    elif mode==3:spec=[(g,perm) for g in bins for perm in (eye,gray)]
    elif mode==4:spec=[(g,perm) for g in bins for perm in (eye,(words+1)%n,(words-1)%n)]
    else:spec=[(g,perm) for g in bins for perm in (eye,gray,(words+1)%n,(words-1)%n)]
    return spec


def run(L,steps):
    from pathlib import Path
    saved=fit.comparison;cacheH={}
    for a,b in [('0001','0010'),('01','001'),('001','010')]:
        for mode in range(6):
            spec=mix(L,mode)
            if mode not in cacheH:
                cacheH[mode]=sum(saved(L,g)[p[:,None],p] for g,p in spec)/len(spec)
            fit.comparison=lambda _L,_g:cacheH[mode]
            v,r,T,H=fit.seek(L,digit(a,L),digit(b,L),[],steps,margin=.022)
            print(L,a,b,mode,v,r,flush=True)
            if v<.001 and r<.9999:
                np.savez_compressed(Path(__file__).resolve().parent/'tmp'/f'dual-{L}-{a}-{b}.npz',K=T,mode=mode)
                break
    fit.comparison=saved

if __name__=='__main__':
    import sys
    for L in map(int,sys.argv[1:]):run(L,280)
