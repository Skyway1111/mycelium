"""Improve the certified quadratic mass profile of the flattened Markov kernel."""
from math import isqrt
import sys
import numpy as np
from flatten import relation,digit,integer_kernel,HERE,certifies
from integer_spectrum import square
from square_profile import shared_upper,search
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

def heal(s,t,L,steps=18):
    A=relation(L,digit(s,L),digit(t,L));K=np.zeros(A.shape)
    with np.load(HERE/'tmp'/f'law-{L}-{s}-{t}.npz') as f:K[np.where(A)]=f['w']
    U=integer_kernel(K,A);d=65536;n=len(K);Q=square(U)
    vals=eigsh(csr_matrix(U/d),k=3,which='LM',return_eigenvectors=False,v0=np.random.default_rng(23).normal(size=n))
    rho=max(abs(vals[:-1]))
    for m in (.0015,.0025,.004,.007):
        cap=int((rho+m)*100000)+1
        if certifies(U,cap) is not None:break
    else:raise ValueError('spectral cap')
    p=np.arange(1,n+1)/n;q=p[:,None];B=p*q;limit=B**.625
    D=np.cumsum(np.sort(U,axis=1)[:,::-1],axis=1)
    by=np.sort(D,axis=0)[::-1].cumsum(0)/(n*d)
    fixed=np.minimum(np.minimum(by,by.T),B+(cap/100000)*np.sqrt(B*((1-p)*(1-q))))
    current=shared_upper(Q,np.zeros(n,dtype=np.int64));ps=[]
    for iter in range(10):
        v=np.maximum(0,current/(n*d*d)-p*p);v[:-1]=np.minimum(v[:-1],v[-2::-1])
        cov=B+np.sqrt(v[:,None]*p*(1-p))
        err=np.minimum(fixed,np.minimum(cov,cov.T))-limit
        i,j=np.unravel_index(err.argmax(),err.shape)
        print(s,t,L,iter,cap,np.sum(err>1e-10),(i+1,j+1),round(float(err.max()),7),flush=True)
        if err.max()<1e-10:
            np.savez_compressed(HERE/f'dual-{L}-{s}-{t}.npz',U=U.astype(np.uint16),rho=cap,penalties=np.array(ps,dtype=np.int64));return
        _,vec=search(Q,int(i+1),steps)
        if any(np.array_equal(vec,pv) for pv in ps):break
        ps.append(vec);current=np.minimum(current,shared_upper(Q,vec))
if __name__=='__main__':heal(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 18)
