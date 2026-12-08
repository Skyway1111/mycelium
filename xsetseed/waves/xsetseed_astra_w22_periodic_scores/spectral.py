"""Separate all uniform-marginal edge laws from the 3/5 maximal-correlation ball."""
from argparse import ArgumentParser
import numpy as np
from scipy.optimize import linprog,linear_sum_assignment
from scipy.linalg import eigh,null_space
from scipy.sparse import coo_matrix,csr_matrix,hstack
from graph import relation
from proofs import HERE


def witness(L,s,t,steps):
    n=1<<L;G=relation(L,s,t);x,y=np.where(np.triu(G));E=len(x);P=np.zeros((n,n));A=G.astype(float)
    for _ in range(90):A/=A.sum(1,keepdims=True);A/=A.sum(0)
    P=(A+A.T)/2;indices=np.arange(E);off=x!=y
    bal=coo_matrix((np.ones(E+sum(off)),(np.r_[x,y[off]],np.r_[indices,indices[off]])),shape=(n,E+1)).tocsr()
    basis=null_space(np.ones((1,n)));features=[];signs=[];rows=[];lower=0
    for it in range(steps):
        ev,B=eigh(basis.T@P@basis);order=np.argsort(-np.abs(ev));ev=ev[order];B=basis@B[:,order]
        for j in range(min(14,len(ev))):
            if it and abs(ev[j])<=lower+.0003:continue
            z=B[:,j];q=1 if ev[j]>0 else -1;features.append(z);signs.append(q);rows.append(np.r_[q*z[x]*z[y]*(1+off),-1])
        lp=linprog(np.r_[np.zeros(E),1],A_ub=csr_matrix(np.stack(rows)),b_ub=np.zeros(len(rows)),A_eq=bal,b_eq=np.ones(n),bounds=(0,None),method='highs',options={'threads':1});assert lp.success
        lower=lp.fun;P[x,y]=P[y,x]=lp.x[:-1]
        if it%10==0:print(L,s,t,it,lower,ev[0],len(rows),flush=True)
        if lower>.6006:
            weights=-lp.ineqlin.marginals;sel=weights>1e-9;z=np.array(features)[sel];q=np.array(signs)[sel];w=weights[sel];f=(z*np.sqrt(w[:,None])).T;v=f*q
            # Rows are centered exactly by subtracting column sums after rounding.
            a=np.rint(f*65536).astype(np.int64);a=n*a-a.sum(0,keepdims=True);b=a*q;c=a@b.T;w0=int((a*a).sum());_,perm=linear_sum_assignment(np.where(G,c,10*w0));value=int(c[np.arange(n),perm].sum())
            assert 5*value>3*w0
            from typed import potentials
            u,p=potentials(c,G) if max(abs(c.ravel()))<10**6 else integer_prices(c,G,perm)
            assert np.all((u[:,None]+p)[G]<=c[G]) and 5*(int(u.sum())+int(p.sum()))>3*w0
            np.savez_compressed(HERE/f'spectral-{L}-{s}-{t}.npz',A=a,B=b,u=u,v=p);print('integer correlation >',value/w0,'rank',a.shape[1],flush=True);return
    print('tested lower',lower,flush=True)


def integer_prices(c,G,perm):
    n=len(c);x=np.arange(n);m=c[x,perm];v=np.zeros(n,dtype=np.int64);cc=np.where(G,c-m[:,None],1<<57)
    for _ in range(n):
        t=np.minimum(v,(v[perm,None]+cc).min(0))
        if np.array_equal(t,v):break
        v=t
    return m-v[perm],v

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('L',type=int);p.add_argument('s',type=int);p.add_argument('t',type=int);p.add_argument('--steps',type=int,default=100);args=p.parse_args();witness(args.L,args.s,args.t,args.steps)
