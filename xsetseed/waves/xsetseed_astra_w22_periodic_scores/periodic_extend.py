"""Extend the finite rectangle duals before spending iterations on the harder phases."""
from argparse import ArgumentParser
from scipy.linalg import eigvalsh
import numpy as np
from graph import digit,relation
from periodic_census import groups
from periodic_proof import HERE,integer_kernel,weak
from weak_search import for_sizes,find


def run(L,phase,search):
    a,b,_=list(groups(L).values())[phase];dest=HERE/f'weak-{L}-{a}-{b}.npz'
    if not dest.exists():
        A=relation(L,digit(a,L),digit(b,L));U=integer_kernel(A.astype(float),A)
        n=len(U);scale=U[0].sum();v=eigvalsh(U/scale-1/n);rho=max(abs(v[0]),v[-1])+.0002
        count,worst=for_sizes(U,rho)
        if count and search:find(L,a,b)
        elif not count:np.savez_compressed(HERE/'tmp'/f'weak-{L}-{a}-{b}.npz',U=U)
        else:print(L,a,b,'unresolved',count,worst);return
        answer=weak(L,a,b,True)
    else:answer=weak(L,a,b)
    print(answer,flush=True)

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('L',type=int);p.add_argument('phases',type=int,nargs='+');p.add_argument('--search',action='store_true');o=p.parse_args()
    for i in o.phases:run(o.L,i,o.search)
