"""Finite rectangle dual with projected quadratic estimates and exact integer verification."""
import sys
from pathlib import Path
from structural import HERE
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w22_periodic_scores'))
from graph import relation,digit
from periodic_proof import integer_kernel
from weak_search import for_sizes
import numpy as np

def unweighted(s,t,L):
    A=relation(L,digit(s,L),digit(t,L))
    return integer_kernel(A.astype(float),A)

def explore(s,t,L):
    from scipy.linalg import eigh
    U=unweighted(s,t,L);K=U/U[0].sum();n=len(U)
    v,V=eigh(K-1/n);order=np.argsort(-abs(v));v=v[order];V=V[:,order]
    P=np.arange(1,n+1)/n
    def top(M):return np.cumsum(np.sort(np.cumsum(np.sort(M,axis=1)[:,::-1],axis=1),axis=0)[::-1],axis=0)
    by=top(K)/n
    p=P[:,None];q=P[None,:];base=p*q;lim=(p*q)**.625
    mu0=np.minimum(by,by.T);mu=np.minimum(mu0,base+abs(v[0])*np.sqrt(p*(1-p)*q*(1-q)))
    print('spectrum',s,t,L,np.round(v[:12],4),'initial',np.sum(mu>lim+1e-10),flush=True)
    bounds=[]
    for j in range(min(45,n-1)):
        a=np.sort(V[:,j]);b=np.maximum(np.cumsum(-a),np.cumsum(a[::-1]))
        bounds.append(b**2/n)
        var=v[j+1]**2*P*(1-P)+np.sum((v[:j+1]**2-v[j+1]**2)[:,None]*bounds,axis=0)
        est=base+np.sqrt(np.maximum(0,var[:,None])*q*(1-q))
        mu=np.minimum(mu,np.minimum(est,est.T))
        lin=abs(v[j+1])*P*(1-P)+np.sum((abs(v[:j+1])-abs(v[j+1]))[:,None]*bounds,axis=0)
        mu=np.minimum(mu,base+np.sqrt(lin[:,None]*lin[None,:]))
    for cutoff in [2,3,4,5,6,8,12]:
        rest=abs(v[cutoff]);lin=rest*P*(1-P)
        for j in range(0,cutoff,2):
            cols=V[:,j:min(cutoff,j+2)]*np.sqrt(abs(v[j:min(cutoff,j+2)])-rest)
            if cols.shape[1]==1: lin+=bounds[j]*(abs(v[j])-rest);continue
            theta=np.pi*np.arange(128)/128
            proj=np.sort(cols@np.array([np.cos(theta),np.sin(theta)]),axis=0)
            b=np.maximum((-proj).cumsum(0),proj[::-1].cumsum(0)).max(1)
            lin+=b**2/(n*np.cos(np.pi/256)**2)
        mu=np.minimum(mu,base+np.sqrt(lin[:,None]*lin[None,:]))
    code=K@K;d=np.diag(code).copy();np.fill_diagonal(code,0)
    byrow=np.c_[d,d[:,None]+np.cumsum(np.sort(code,axis=1)[:,::-1][:,:-1],axis=1)]
    square=np.diag(np.cumsum(np.sort(byrow,axis=0)[::-1],axis=0))/n
    var=np.maximum(0,square-P**2);var[:-1]=np.minimum(var[:-1],var[-2::-1])
    est=base+np.sqrt(var[:,None]*q*(1-q));mu=np.minimum(mu,np.minimum(est,est.T))
    ii,jj=np.where(mu>lim+1e-10)
    idx=np.unravel_index(np.argmax(mu-lim),mu.shape)
    print('remaining',len(ii),'size bounds',[(k.min(),k.max()) for k in [ii,jj]] if len(ii) else [],'worst',idx,float((mu-lim)[idx]),flush=True)
    return U,idx

if __name__=='__main__':
    for s,t in [('0001','0010'),('0010','0100'),('01','001')]: explore(s,t,10)
