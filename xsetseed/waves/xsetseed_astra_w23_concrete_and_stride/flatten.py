"""Discover a regular physical law by reducing the leading signed eigenvalues."""
from pathlib import Path
import sys,os
import numpy as np
from finite import relation,digit,integer_kernel,HERE
from integer_spectrum import certifies

def profiles(K,rho):
    n=len(K);p=np.arange(1,n+1)/n;B=p[:,None]*p;cap=B**.625
    by=np.sort(np.cumsum(np.sort(K,axis=1)[:,::-1],axis=1),axis=0)[::-1].cumsum(0)/n
    mu=np.minimum(np.minimum(by,by.T),B+rho*np.sqrt(B*((1-p)[:,None]*(1-p))))
    code=K@K;d=np.diag(code).copy();np.fill_diagonal(code,0)
    prof=np.c_[d,d[:,None]+np.sort(code,axis=1)[:,::-1][:,:-1].cumsum(1)]
    a=np.diag(np.sort(prof,axis=0)[::-1].cumsum(0))/n-p*p
    a[:-1]=np.minimum(a[:-1],a[-2::-1]);a=np.maximum(a,0)
    cov=B+np.sqrt(a[:,None]*(p*(1-p)))
    mu=np.minimum(mu,np.minimum(cov,cov.T));failed=np.where(mu>cap+1e-10)
    if 0<len(failed[0])<150:
        print('unresolved sizes',failed[0].min()+1,failed[0].max()+1,'worst',tuple(int(v)+1 for v in np.unravel_index((mu-cap).argmax(),mu.shape)),flush=True)
    return len(failed[0]),float((mu-cap).max())

def find(s,t,L):
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import eigsh
    n=1<<L;A=relation(L,digit(s,L),digit(t,L));x,y=np.where(A)
    mat=csr_matrix(A,dtype=float);w=mat.data; original=None
    seed=np.random.default_rng(23).normal(size=n)
    out=HERE/'tmp'/f'law-{L}-{s}-{t}.npz'
    steps=int(os.environ.get("LAW_STEPS",75));spectral_only=bool(int(os.environ.get("LAW_SPECTRAL_ONLY",0)))
    for it in range(steps):
        for _ in range(50):
            scale=1/np.sqrt(np.asarray(mat.sum(axis=1)).ravel());w*=scale[x]*scale[y]
        if original is None:original=w.copy()
        sigma,V=eigsh(mat,k=11,which='LM',v0=seed,tol=1e-7);keep=abs(sigma-1)>1e-4;V=V[:,keep];sigma=sigma[keep]
        rho=abs(sigma).max()
        if spectral_only and (it%12==0 or it==steps-1):
            print(s,t,L,it,round(rho,5),flush=True)
            if it==0 or rho<best:
                best=rho;np.savez_compressed(out,w=w)
        if not spectral_only and it%3==0:
            bad,err=profiles(mat.toarray(),rho+.0007)
            print(s,t,L,it,round(rho,5),bad,round(err,7),flush=True)
            if it==0 or (bad,err)<best:
                best=(bad,err);np.savez_compressed(out,w=w)
            if not bad:
                U=integer_kernel(mat.toarray(),A)
                realrho=max(abs(eigsh(csr_matrix(U),k=3,which='LM',v0=seed,return_eigenvectors=False)[:-1]))/65536
                for margin in (.0015,.0025,.004,.007):
                    cap=int(1e5*(realrho+margin))+1
                    if certifies(U,cap) is None:continue
                    if profiles(U/65536,cap/100000)[0]==0:
                        np.savez_compressed(HERE/f'dual-{L}-{s}-{t}.npz',U=U.astype(np.uint16),rho=cap);return
                    break
        weights=np.sign(sigma)*np.maximum(0,abs(sigma)-float(os.environ.get('LAW_RHO',.43)))
        change=np.zeros(len(w))
        for col,b in zip(V.T,weights):change+=b*col[x]*col[y]
        w*=np.exp(np.clip(-n*.24*change,-.4,.4))
        # Keep very small degree rows from accumulating large exceptional entries.
        w[:]=np.maximum(w,original*float(os.environ.get("LAW_FLOOR",.55)))
if __name__=='__main__':find(sys.argv[1],sys.argv[2],int(sys.argv[3]))
