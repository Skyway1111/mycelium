"""Separation on the five-parameter four-layer extension of the width-six law."""
from functools import cache
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from graph import relation

@cache
def columns():
    n=32;sets=[0,1]
    for k in (1,2,4,8,16):sets=[a|(b<<k) for a in sets for b in sets if not b&~a]
    xs=np.arange(n);M=(((np.array(sets,dtype=np.uint32)[:,None]>>xs)&1)).astype(int)
    F=M.copy()
    for j in (1,2,4,8,16):F+=M[:,xs^j]
    raw=np.zeros((n+1,n+1),int)
    for k in range(n+1):raw[k,1:]=np.sort(F[M.sum(1)==k],axis=1)[:,::-1].cumsum(1).max(0)
    ub=np.sort(np.diff(raw,axis=1),axis=1)[:,::-1];m=np.arange(33)[:,None]>xs
    out=np.zeros((4,33,128,5),dtype=np.int16)
    for i,j in product(range(4),repeat=2):
        a,b=i//2,j//2;cross=(i^j)&1;pos=(1 if a!=b else (2 if a else 0)) if not cross else (3 if a!=b else (4 if a else -1))
        if pos>=0:out[i,:,j*n:(j+1)*n,pos]=ub if cross else m
    return out

def search():
    n=128;cols=columns();fn=Path(__file__).with_name('tmp')/'layer7-cut.npz';A=[];B=[];weights=np.array([.27,.07,.21,.11,.02]);rng=np.random.default_rng(223)
    sizes=np.arange(1,n+1)
    for turn in range(70):
        if turn:
            lp=linprog([0]*5+[1],A_ub=np.c_[A,-np.ones(len(A))],b_ub=B,A_eq=[[1,1,0,6,0,0],[0,1,1,6,6,0]],b_eq=[1,1],bounds=[(0,1)]*5+[(0,None)],method='highs');assert lp.success
            weights=lp.x[:5];print(turn,lp.fun,np.round(weights,5),flush=True)
            if lp.fun>1e-7:return
        vals=cols@weights;choices=(0,1,2,4,6,8,12,16,20,24,28,30,31,32)
        P=np.array(list(product(choices, repeat=4))) if turn<6 else rng.integers(0,33,(25000,4))
        found=[]
        for pos in range(0,len(P),256):
            ps=P[pos:pos+256];q=sum(vals[i,ps[:,i]] for i in range(4))
            order=np.argsort(-q,1);acc=np.take_along_axis(q,order,1).cumsum(1);kk=ps.sum(1)[:,None]
            cap=(kk*sizes)**.625/(n**.25);diff=acc-cap
            c,j=np.unravel_index(diff.argmax(),diff.shape)
            if diff[c,j]>1e-7:
                terms=sum(cols[i,ps[c,i],order[c,:j+1],:].sum(0) for i in range(4));found.append((diff[c,j],terms,cap[c,j]))
        if not found:print('sample feasible',weights);break
        for e,a,b in sorted(found,key=lambda z:-z[0])[:32]:A.append(a);B.append(b)
    np.savez_compressed(fn,weights=weights)

if __name__=='__main__':search()
