"""Fit fractional rectangles by continuous memberships and verify any strict result as integers."""
import argparse
from fractions import Fraction as Q
import numpy as np
from scipy.optimize import linprog
from bulk_price import HERE
from graph import relation
from literal_search import generate


def seed_cover(L,price):
    x,y,cols,m,M=generate(L,'basic')
    n=1<<L
    lp=linprog(price*m[:,0]/(2*n)+m[:,1]/n**2,A_ub=-M,b_ub=-np.ones(len(x)),
               bounds=(0,None),method='highs',options={'threads':1})
    assert lp.success
    selected=np.flatnonzero(lp.x>1e-8)
    drop=lambda s:np.unpackbits(np.frombuffer(s,dtype=np.uint8))
    u=np.array([drop(cols[i][0]) for i in selected])
    v=np.array([drop(cols[i][1]) for i in selected])
    w=lp.x[selected]
    return np.r_[u,v].T,np.r_[v,u].T,np.r_[w,w]/(2*w.sum())


def exact(a,b,w,L,scale):
    n=1<<L
    assert a.shape==b.shape==(n,len(w)) and min(a.min(),b.min(),w.min())>=0
    assert max(a.max(),b.max())<=scale
    assert scale*scale*sum(map(int,w))<1<<62
    x,y=np.where(relation(L,0,0))
    mass=(a.astype(np.int64)*w)@b.astype(np.int64).T
    minimum=int(mass[x,y].min())
    if not minimum:return None
    ls=np.sum(a,axis=0);rs=np.sum(b,axis=0)
    al=Q(scale*sum(int(v)*int(z) for v,z in zip(ls,w)),n*minimum)
    ar=Q(scale*sum(int(v)*int(z) for v,z in zip(rs,w)),n*minimum)
    area=Q(sum(int(v)*int(u)*int(z) for v,u,z in zip(ls,rs,w)),n*n*minimum)
    return (al*ar)**3*area**2


def fit(L,price,steps,seed,extras):
    import torch
    torch.set_num_threads(1);torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    rng=np.random.default_rng(seed)
    u,v,w=seed_cover(L,price)
    n=1<<L
    if extras:
        # Perturb real rectangles, including both directions, so they can split their supports.
        ids=rng.choice(len(w),extras,p=w)
        a=np.logical_xor(u[:,ids],rng.random((n,extras))<.07)
        b=np.logical_xor(v[:,ids],rng.random((n,extras))<.07)
        u=np.c_[u,a];v=np.c_[v,b];w=np.r_[.98*w,np.full(extras,.02/extras)]
    tensor=lambda z:torch.tensor(z,dtype=torch.float32,device=dev,requires_grad=True)
    a=tensor(u);b=tensor(v);q=tensor(np.log(w));edges=torch.tensor(relation(L,0,0),device=dev)
    opt=torch.optim.Adam([{'params':[a,b],'lr':.012},{'params':[q],'lr':.021}])
    best=2.
    for it in range(steps):
        prob=q.softmax(0)
        t=(a*prob)@b.T
        ca=a.mean(0);cb=b.mean(0)
        total=1.5*((ca@prob).log()+(cb@prob).log())+((ca*cb)@prob).log()
        mass=t[edges].clamp_min(1e-12).log()
        tau=.035*(.018**(it/max(1,steps-1)))
        loss=total+4*tau*torch.logsumexp(-mass/tau,0)
        if it%40==0 or it==steps-1:
            value=float((total-4*mass.min()).detach().exp().cpu())
            if value<best:
                best=value
                if best<.99999:
                    get=lambda t:np.rint(t.detach().cpu().numpy()*65535).astype(np.uint16)
                    aa,bb=get(a),get(b);ww=np.maximum(1,np.rint(prob.detach().cpu().numpy()*2**28)).astype(np.int64)
                    value=exact(aa,bb,ww,L,65535)
                    if value is not None and value<1:
                        np.savez_compressed(HERE/f'soft-literal-{L}.npz',a=aa,b=bb,w=ww)
                        print('certified squared objective',value,flush=True);return
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            a.clamp_(0,1);b.clamp_(0,1)
            q.sub_(q.max())
        factor=.06**(it/max(1,steps-1))
        opt.param_groups[0]['lr']=.012*factor
        opt.param_groups[1]['lr']=.021*factor
    print(L,price,seed,steps,extras,best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('L',type=int);p.add_argument('--price',type=float,default=1.45)
    p.add_argument('--steps',type=int,default=2400);p.add_argument('--seed',type=int,default=23701)
    p.add_argument('--extras',type=int,default=64)
    a=p.parse_args();fit(a.L,a.price,a.steps,a.seed,a.extras)
