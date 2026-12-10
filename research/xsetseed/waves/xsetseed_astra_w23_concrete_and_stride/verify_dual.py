"""Certify candidate uniform laws on every physical edge and all endpoint set sizes."""
import argparse
from pathlib import Path
import sys
import numpy as np
from structural import HERE
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w22_periodic_scores'))
from graph import relation,digit
from periodic_proof import validate
from integer_spectrum import certifies,square
from math import isqrt

def check(path):
    _,ls,s,t=path.stem.split('-');L=int(ls);n=1<<L
    with np.load(path) as f:
        assert f['U'].dtype==np.uint16 and f['U'].shape==(n,n) and f['rho'].dtype.kind in 'iu'
        U=f['U'].astype(np.int64);cap=int(f['rho']);penalties=f['penalties'] if 'penalties' in f else []
        skew=(f['skew_p'],f['skew_tris'],f['skew_q']) if 'skew_q' in f else ([],[],[])
    d=validate(U,relation(L,digit(s,L),digit(t,L)))
    # A successful radius test is integer arithmetic, including all matrix squaring.
    steps=certifies(U,cap)
    if steps is None:raise ValueError(f'wrong spectral cap {cap}')
    row=np.cumsum(np.sort(U,axis=1)[:,::-1],axis=1)
    upper=np.sort(row,axis=0)[::-1].cumsum(axis=0)
    A=square(U);diag=np.diag(A).copy();np.fill_diagonal(A,0)
    rows=np.c_[diag,diag[:,None]+np.cumsum(np.sort(A,axis=1)[:,::-1][:,:-1],axis=1)]
    cov=np.diag(np.sort(rows,axis=0)[::-1].cumsum(0))
    if len(penalties):
        from square_profile import shared_upper
        np.fill_diagonal(A,diag)
        for v in penalties:
            assert v.shape==(n,) and max(map(abs,map(int,v)))<1<<34 and n*n*(int(np.max(A))+int(np.abs(v).max()))<1<<63
            cov=np.minimum(cov,shared_upper(A,v))
    if len(skew[2]):
        from skew_profile import profile
        np.fill_diagonal(A,diag)
        for potential,triangle,quantum in zip(*skew,strict=True):
            cov=np.minimum(cov,profile(A,potential,triangle,int(quantum)))
    var=[n*int(a)-(d*k)**2 for k,a in enumerate(cov,1)]
    var[:-1]=[min(v,w) for v,w in zip(var[:-1],var[-2::-1])]
    holes=[]
    for i in range(1,n+1):
        for j in range(i,n+1):
            base=i*j*d
            radial=isqrt((i*j*(n-i)*(n-j))*(d*cap)**2)
            h=min((100000*base+radial)//(100000*n), int(upper[i-1,j-1]),int(upper[j-1,i-1]),i*d,
                  (base+isqrt(var[i-1]*j*(n-j)))//n,(base+isqrt(var[j-1]*i*(n-i)))//n)
            if h**8*n*n>d**8*(i*j)**5:holes.append((i,j))
    if holes:raise ValueError(f'{len(holes)} unsupported sizes, first {holes[0]}')
    return L,s,t,int(np.count_nonzero(U)),d,cap,steps,n*(n+1)//2

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='*',type=Path);a=p.parse_args()
    print('width,s,t,physical_entries_used,row_sum,rho_over_100000,square_steps,size_pairs',flush=True)
    for f in a.paths or sorted(HERE.glob('dual-*.npz')):print(*check(f),sep=',',flush=True)
