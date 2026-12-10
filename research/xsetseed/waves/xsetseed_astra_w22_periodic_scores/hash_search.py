"""Optimize balanced Walsh tests whose signs can depend independently on the low words."""
from argparse import ArgumentParser
from functools import cache
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from graph import relation,digit

HERE=Path(__file__).resolve().parent

@cache
def truth(m):
    b=1<<m;i=np.arange(b);f=np.arange(1<<b,dtype=int)
    return (1-2*((f[:,None]>>i)&1)).astype(np.int8)


def fit(L,s,t,m,iters=50):
    n=1<<L;b=1<<m;A=relation(L,s,t);x,y=np.where(A);h=(x^y)>>m;u=x&(b-1);v=y&(b-1)
    # The graph is symmetric. Average each oracle test with its transpose.
    terms=np.unique(h*b*b+np.minimum(u,v)*b+np.maximum(u,v));h,uv=divmod(terms,b*b);u,v=divmod(uv,b)
    S=np.arange(1,n//b);par=np.array([1-2*(i.bit_count()%2) for i in range(n//b)],dtype=np.int8)
    chars=par[S[:,None]&h];F=truth(m); tests=[]; codes=[];known=set()
    def insert(mask,p,q):
        if p>q:p,q=q,p
        if (mask,p,q) in known:return
        known.add((mask,p,q));vals=par[mask&h]*(F[p,u]*F[q,v]+F[p,v]*F[q,u]);codes.append((mask,p,q));tests.append(vals/2)
    for k in S:
        insert(int(k),0,0);insert(int(k),0,len(F)-1)
    best=None
    for it in range(iters):
        M=np.array(tests).T
        # Maximize the minimum mean sign product.
        cost=np.zeros(M.shape[1]+1);cost[-1]=-1
        lp=linprog(cost,A_ub=np.c_[-M,np.ones(len(h))],b_ub=np.zeros(len(h)),A_eq=[np.r_[np.ones(M.shape[1]),0]],b_eq=[1],bounds=[(0,None)]*M.shape[1]+[(-1,1)],method='highs',options={'threads':1})
        assert lp.success,lp.message;rho=lp.x[-1];weights=-lp.ineqlin.marginals
        sel=np.flatnonzero(lp.x[:-1]>1e-9);best=(rho,[codes[j] for j in sel],lp.x[sel],M[:,sel]);new=[]
        # For each high character exhaust all first-side Boolean signs; the best
        # second-side signs follow from a signed sum of the low-word incidence.
        for j,k in enumerate(S):
            w=weights*chars[j];D=np.bincount(u*b+v,weights=w,minlength=b*b).reshape(b,b);D=(D+D.T)/2
            vec=F[:len(F)//2].astype(float)@D;scores=np.abs(vec).sum(1)
            top=np.argsort(scores)[-min(3,len(scores)):]
            for p in top:
                if scores[p]<=rho+1e-7:continue
                q=sum(int(vec[p,i]<0)<<i for i in range(b));new.append((scores[p],int(k),int(p),q))
        if not new:break
        for val,k,p,q in sorted(new,reverse=True)[:100]:insert(k,p,q)
    return best


def main():
    p=ArgumentParser();p.add_argument('L',type=int);p.add_argument('pairs',help='concrete pairs, format s:t,s:t');p.add_argument('--m',type=int,default=2);p.add_argument('--rounds',type=int,default=50);a=p.parse_args()
    for z in a.pairs.split(','):
        s,t=map(int,z.split(':'));r,spec,w,M=fit(a.L,s,t,a.m,a.rounds);print(a.L,s,t,a.m,r,len(w),flush=True)
        if r>.60001:
            import json
            den=1000000;weights=np.maximum(0,np.rint(den*w).astype(int));d=int(weights.sum());v=int(np.min(np.rint(2*M).astype(int)@weights));assert v>1.2*d
            (HERE/'tmp'/f'hash-{a.L}-{s}-{t}-{a.m}.json').write_text(json.dumps(dict(L=a.L,s=s,t=t,m=a.m,tests=[[*k,int(q)] for k,q in zip(spec,weights) if q]),separators=(',',':'))+'\n')
if __name__=='__main__':main()
