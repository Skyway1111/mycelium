"""Integer spectral and two-step profile certificates at longer widths."""
from argparse import ArgumentParser
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from graph import digit,relation
from periodic_census import groups
from periodic_proof import HERE,weak,integer_kernel
from integer_spectrum import certifies

def run(L,k):
    a,b,_=list(groups(L).values())[k];dest=HERE/f'weak-{L}-{a}-{b}.npz'
    if not dest.exists():
        A=relation(L,digit(a,L),digit(b,L));U=integer_kernel(A.astype(float),A);del A
        vals=eigsh(csr_matrix(U),k=3,which='LM',return_eigenvectors=False,v0=np.random.default_rng(223).normal(size=len(U)))
        rho=max(abs(np.sort(vals)[:-1]))/int(U[0].sum())
        for margin in (.006,.012,.025):
            cap=int(100000*(rho+margin))+1
            if certifies(U,cap) is not None:break
        else:raise ValueError('no outward spectral certificate')
        np.savez_compressed(dest,U=U.astype('int32'),rho=cap,square_method=1)
    res=weak(L,a,b);print(*res[:-1],res[-1][:3],flush=True)

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('L',type=int);p.add_argument('phases',type=int,nargs='+');o=p.parse_args()
    for k in o.phases:run(o.L,k)
