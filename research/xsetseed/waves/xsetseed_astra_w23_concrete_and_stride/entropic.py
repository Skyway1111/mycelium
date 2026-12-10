"""Price physical edges with exponential-moment endpoint potentials, using a tangent LP for discovery."""
from argparse import ArgumentParser
from itertools import product
import csv,sys
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from structural import HERE
from bulk_price import W22
from proofs import PRICE,certificate,freeze
from typed import UNIT,best_rate,potentials
from graph import relation

def discover(cost,edge,h):
    n=len(cost);x,y=np.where(edge);m=len(x);row=[np.repeat(np.arange(m),2)];col=[np.stack((x,n+y),axis=1).ravel()];val=[np.ones(2*m)];rhs=[h*cost[x,y]/UNIT]
    j=np.arange(2*n);off=m
    for a in (-12,-8,-5,-3,-2,-1,-.5,0,.5,1,2,3,5,8,12):
        f=2.**-a;d=-np.log(2)*f
        # z >= exp2(-a) + d*(u-a), in dimensionless h-scaled log units.
        row.append(np.repeat(off+j,2));col.append(np.stack((j,2*n+j),axis=1).ravel());val.append(np.tile((d,-1),2*n));rhs.append(np.full(2*n,-f+d*a));off+=2*n
    A=coo_matrix((np.concatenate(val),(np.concatenate(row),np.concatenate(col))),shape=(off,4*n)).tocsc()
    sol=linprog(np.r_[np.zeros(2*n),np.ones(2*n)],A_ub=A,b_ub=np.concatenate(rhs),bounds=[(None,None)]*(2*n)+[(0,None)]*(2*n),method='highs',options={'threads':1});assert sol.success
    u=np.rint(sol.x[:n]*(UNIT/h)).astype(np.int64);D=np.where(edge,cost,10**8)
    v=(D-u[:,None]).min(0);u=(D-v).min(1);assert np.all((u[:,None]+v<=D)[edge]);return u,v

def main():
    ap=ArgumentParser();ap.add_argument('L',type=int);ap.add_argument('s',type=int);ap.add_argument('t',type=int);a=ap.parse_args();k=(a.L,a.s,a.t)
    source=HERE/'score7.npz' if k==(7,0,0) else W22/'scores'/('score-%s-%s-%s.npz'%k)
    if a.L==6:U,V=freeze(W22/'tmp'/'transport-6-0-0.npz')
    else:
        with np.load(source) as f:U,V=f['U'],f['V']
    G=relation(*k);D=np.zeros(G.shape,np.int32);_,cut,*_=certificate(*k,U,V,edge_prices=D);u,v=potentials(D,G);p,h=best_rate(u,v);base=p;win=(p,h,u,v)
    for h in sorted({4,16,64,256,max(1,h//2),max(1,h),max(1,2*h)}):
        u,v=discover(D,G,h);p,j=best_rate(u,v)
        if p>win[0]:win=p,j,u,v
    p,h,u,v=win
    print(*k,float(base),float(p),h,flush=True)
    if p>base:
        path=HERE/'tmp'/('exp-%s-%s-%s.npz'%k);np.savez_compressed(path,u=u,v=v,h=h)
if __name__=='__main__':main()
