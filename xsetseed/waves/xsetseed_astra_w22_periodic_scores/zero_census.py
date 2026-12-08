"""Sufficient exact zero tests for repeated score filters on arbitrary stride classes."""
from argparse import ArgumentParser
from fractions import Fraction
from functools import cache
from pathlib import Path
import csv
import numpy as np
from graph import classes,relation,orbit,period_keys
from periodic_proof import HERE,comparator,integer_kernel,matrices,chol_witness,psd,validate,polynomial

@cache
def floating(L,mode):
    A,d=comparator(L,mode);return A/d

def candidate(L,s,t,steps):
    import dual_fit as fit
    A=relation(L,s,t);n=len(A)
    for mode in (1,2,0,3):
        H=floating(L,mode)
        orig=fit.comparison;fit.comparison=lambda L,g:H
        try:err,rho,T,_=fit.seek(L,s,t,[],steps,margin=.015)
        finally:fit.comparison=orig
        if err>.002 or rho>=.997:continue
        U=integer_kernel(T,A);ds={'U':U.astype('int32'),'mode':mode}
        try:
            for j,(M,q) in enumerate(matrices(L,mode,U),1):
                k,C=chol_witness(M,q);ds['k'+str(j)]=k;ds['C'+str(j)]=C.astype('int32')
        except (AssertionError,ValueError):continue
        return ds
    return None

def check(L,s,t,data):
    U=data['U'].astype('int64');d=validate(U,relation(L,s,t));mode=int(data['mode'])
    for j,(M,q) in enumerate(matrices(L,mode,U),1):assert psd(M,q,int(data['k'+str(j)]),data['C'+str(j)].astype('int64'))
    return d,mode

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('L',type=int);p.add_argument('--make',action='store_true');p.add_argument('--steps',type=int,default=95);p.add_argument('--shard',nargs=2,type=int,default=(0,1));p.add_argument('--limit',type=int);p.add_argument('--period',action='store_true');o=p.parse_args()
    L=o.L;polynomial(2,3,5);polynomial(4,27,50);dest=HERE/'zero-laws';dest.mkdir(exist_ok=True)
    keys=period_keys(L) if o.period else sorted(classes(L));subset=keys[o.shard[0]::o.shard[1]][:o.limit]
    print('width,s,t,multiplicity,scale,comparison',flush=True)
    for s,t in subset:
        path=dest/f'{L}-{s}-{t}.npz'
        if o.make and not path.exists():
            ds=candidate(L,s,t,o.steps)
            if ds is not None:np.savez_compressed(path,**ds)
        if path.exists():
            with np.load(path) as z:d,m=check(L,s,t,z)
            print(L,s,t,len(orbit(L,s,t)),d,m,sep=',',flush=True)
