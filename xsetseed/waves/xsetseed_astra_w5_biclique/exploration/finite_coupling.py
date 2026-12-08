"""Search a supported coupling and round it to an exact integer transport."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from pathlib import Path
from sys import argv

def find(n):
    table=np.loadtxt(f'patterns_{n}.txt',dtype=int);m,w=table.T
    ny=16;nx=w.sum();allowed=m[:,None]>>np.arange(ny)&1
    P=allowed.astype(float);freq=w/nx
    best=1.;saved=None
    for step in range(1500):
        for _ in range(3 if step>0 else 60):
            P/=P.sum(axis=1)[:,None];P/=ny*(freq@P)
        P/=P.sum(axis=1)[:,None]
        u=P-1/ny;ev,vec=np.linalg.eigh(ny*(u.T*freq)@u)
        if ev[-1]<best:best=ev[-1];saved=P.copy()
        if step in [0,100,500,1499]: print(n,step,best**.5,flush=True)
        v=vec[:,-1]
        P*=np.exp(-.5/(1+step/250)**.6*(P@v)[:,None]*v)
    P=saved
    for _ in range(200):
        P/=P.sum(axis=1)[:,None];P/=ny*(freq@P)
    Q=2**17
    M=np.floor(P*(Q*w[:,None])).astype(np.int64)
    a=Q*w-M.sum(axis=1);b=Q*nx//ny-M.sum(axis=0)
    assert min(a)>=0 and min(b)>=0 and max(a)<32 and max(b)<len(w)+1
    # Missing integer mass is a bipartite flow on supported cells.
    rows,cols=np.where(allowed);k=len(w);t=k+ny+1
    ii=np.r_[np.zeros(k,dtype=int),rows+1,k+1+np.arange(ny)]
    jj=np.r_[1+np.arange(k),k+1+cols,np.full(ny,t,dtype=int)]
    cap=np.r_[a,np.full(len(rows),64),b]
    flow=maximum_flow(csr_matrix((cap,(ii,jj)),shape=(t+1,t+1)),0,t)
    assert flow.flow_value==sum(a)
    M+=flow.flow[1:k+1,k+1:t].toarray()
    assert np.all(M.sum(axis=1)==Q*w) and np.all(M.sum(axis=0)==Q*nx//ny)
    with open(f'coupling_{n}.txt','w') as f:
        print(Q,file=f)
        np.savetxt(f,np.c_[m,w,M],fmt='%d')
    print(n,'final',np.linalg.svd((M/(Q*w[:,None])-1/ny)*np.sqrt(ny*freq[:,None]),compute_uv=False)[0],flush=True)
if __name__=='__main__':
    for n in map(int,argv[1:]):find(n)
