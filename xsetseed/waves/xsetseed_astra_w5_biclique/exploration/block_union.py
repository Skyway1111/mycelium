from itertools import product
from sys import argv
import numpy as np

def edges(B,g,h):
    n=1<<B;u,v=np.indices((n,n))
    E=np.zeros((n,n),dtype=bool)
    for a,b in product(range(2),repeat=2):
        E[u^v,((u+g+a)^(v+h+b))&(n-1)]=True
    return E

def minimize(E,steps):
    n=len(E);P=E.astype(float)
    for _ in range(30):P/=P.sum(0);P/=P.sum(1)[:,None]
    best=2
    for i in range(steps+1):
        U=P-1/n
        _,sv,v=np.linalg.svd(U,full_matrices=False)
        if sv[0]<best:best=sv[0];saved=P.copy()
        if best<.17:break
        d=U@v[0]
        P*=np.exp(-1.6*d[:,None]*v[0])
        for _ in range(2):P/=P.sum(0);P/=P.sum(1)[:,None]
    return best,saved
if __name__=='__main__':
    rng=np.random.default_rng(3)
    for B in map(int,argv[1:]):
        n=1<<B;out=[]
        for g,h in product(range(n//2),repeat=2):
            E=edges(B,g,h)
            L=(E.mean())**(-1/3)
            threshold=(L**2+L-1)/((2*L-1)*(L**2+L+1))
            r,_=minimize(E,0)
            out.append((r-threshold,g,h,threshold))
        buf=[]
        for _,g,h,t in sorted(out)[:8]:
            r,P=minimize(edges(B,g,h),250)
            buf.append((r-t,g,h,t,r))
        pred=min(buf)
        print(B,pred,flush=True)
