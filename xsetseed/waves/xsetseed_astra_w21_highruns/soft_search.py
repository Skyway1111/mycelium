"""Optimize finite positive scores with a separate normalization for each label."""
import numpy as np
from embedding import signed_fit, rows

def data(L,s,t,centers,seed):
    _,U,J=signed_fit(L,s,t,300); rng=np.random.default_rng(seed)
    random=rng.choice([-1.,1.],(U.shape[1],centers//2))
    Z=np.c_[random,-random]
    return .65*U@Z,.65*(U*J)@Z


def fit(L,s=0,t=0,Z=48,iters=700,seed=21):
    N=1<<L;p=1.6
    U,V=data(L,s,t,Z,seed)
    R=rows(L,s,t)
    edges=np.array([[(m>>j)&1 for j in range(N)] for m in R],dtype=bool)
    moment=np.zeros((2,N,Z));vel=moment.copy();best=-99
    for it in range(iters):
        f=np.exp(U);f/=np.mean(f**p,axis=0)**(1/p)
        g=np.exp(V);g/=np.mean(g**p,axis=0)**(1/p)
        # The endpoint powers make the construction insensitive to unequal scores.
        angles=[.5,.75,1,1.25,1.5] if it>iters//3 else [.75,1,1.25]
        if it>2*iters//3:angles=[0,.25,.5,.75,1,1.25,1.5,1.75,2]
        temp=.025*(.08**(it/iters))
        pieces=[];floor=None
        for theta in angles:
            A=f**theta;B=g**(2-theta);C=(A@B.T)/Z
            low=np.min(C[edges])
            floor=low if floor is None else min(floor,low)
            pieces.append((theta,A,B,C))
        if it>2*iters//3 and floor>best:best=floor;res=(U.copy(),V.copy())
        dw=np.zeros_like(moment)
        for theta,A,B,C in pieces:
            weight=np.where(edges,np.exp(np.minimum(0,(floor-C)/temp)),0)
            dw[0]+=theta*A*(weight@B)/Z
            dw[1]+=(2-theta)*B*(weight.T@A)/Z
        dw[0]-=(f**p/N)*dw[0].sum(0)
        dw[1]-=(g**p/N)*dw[1].sum(0)
        dw/=max(np.abs(dw).max(),1e-24)
        moment=.90*moment+.10*dw;vel=.99*vel+.01*dw**2
        step=.034*(.08**(it/iters))
        uv=step*moment/(np.sqrt(vel)+1e-8)
        U+=uv[0];V+=uv[1];U-=U.mean(0);V-=V.mean(0)
    U,V=res
    f=np.exp(U);f/=np.mean(f**p,axis=0)**(1/p)
    g=np.exp(V);g/=np.mean(g**p,axis=0)**(1/p)
    lower=min(((f**theta)@(g**(2-theta)).T/Z)[edges].min() for theta in np.linspace(0,2,49))
    return np.log2(lower),np.log(f),np.log(g)

if __name__=='__main__':
    import sys
    for arg in sys.argv[1:]:
        L,s,t,Z,iters=map(int,arg.split(','))
        rate,F,G=fit(L,s,t,Z,iters)
        print(L,s,t,Z,iters,rate,flush=True)
        if rate>.00001:np.savez(f'candidate-{L}-{s}-{t}.npz',F=F,G=G)
