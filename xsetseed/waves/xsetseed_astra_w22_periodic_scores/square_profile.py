"""Endpoint penalties for exact bounds on same-set two-step mass."""
import numpy as np


def upper(C,k,p,gradient=False):
    n=len(C);D=C-p[None,:];diag=np.diag(C);np.fill_diagonal(D,-(1<<54))
    if k==1:return int(diag.max()),np.zeros(n)
    ids=np.argpartition(D,n-k+1,axis=1)[:,n-k+1:]
    sums=diag+np.take_along_axis(D,ids,axis=1).sum(1)+(k-1)*p
    ix=np.argpartition(sums,n-k)[n-k:];value=int(sums[ix].sum())
    if not gradient:return value,None
    g=-np.bincount(ids[ix].ravel(),minlength=n);g[ix]+=k-1
    return value,g


def search(C,k,steps=90):
    n=len(C);p=np.zeros(n);mean=p.copy();variance=p.copy()
    C=C.astype('int64');magnitude=float(np.diag(C).mean())/max(k,2);best=None
    for it in range(steps):
        u=np.rint(p).astype('int64');v,g=upper(C,k,u,True)
        if best is None or v<best[0]:best=v,u
        mean=.86*mean+.14*g;variance=.97*variance+.03*g*g
        p-=magnitude*.28*.12**(it/steps)*mean/(np.sqrt(variance)+.01);p-=np.median(p)
    return best


def shared_upper(C,p):
    n=len(p);D=C-p[None,:];diag=np.diag(C);np.fill_diagonal(D,-(1<<54))
    sorted_rows=np.sort(D,axis=1)[:,::-1]
    byrow=np.c_[diag, diag[:,None]+np.cumsum(sorted_rows[:,:-1],axis=1)]
    byrow+=p[:,None]*np.arange(n)
    return np.diag(np.cumsum(np.sort(byrow,axis=0)[::-1],axis=0))
