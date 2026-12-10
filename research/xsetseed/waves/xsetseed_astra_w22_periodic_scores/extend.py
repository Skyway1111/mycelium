"""Warm-start longer local score tables from their strongest known substring."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import numpy as np
import torch
from graph import canonical,shear,relation
from train import HERE


def parents(w):
    ret={}
    for path in (HERE/'tmp').glob(f'candidate-{w}-*-*.npz'):
        s,t=map(int,path.stem.split('-')[2:]);z=np.load(path);ret[s,t]=(float(z['price']),z['F'],z['G'])
    if w in (7,8,9):
        with np.load(HERE.parent/'xsetseed_astra_w21_highruns'/f'scores-{w}-0-0.npz') as z:
            ret[0,0]=({7:.028226,8:.086126,9:.144520}[w],z['left']*5*np.log1p(1/32768),z['right']*5*np.log1p(1/32768))
    return ret


def extensions(L,pool):
    from planner import orbit
    w=L-1;keys={}
    for (s,t),(p,*_) in pool.items():
        for a,b in orbit(w,s,t):
            for u in range(2):
                for v in range(2):
                    for i,j in ((a|(u<<w),b|(v<<w)),(a*2+u,b*2+v)):
                        k=canonical(L,i,j)[:2];keys[k]=max(keys.get(k,0),p)
    return sorted(keys,key=lambda k:(-keys[k],k))


def fit(L,chunk,pool,steps,seed):
    n=1<<L;w=L-1;m=(1<<w)-1;x=np.arange(n);A=[];B=[];P=[];torch.manual_seed(seed);rng=np.random.default_rng(seed)
    for s,t in chunk:
        opts=[]
        for h in (0,1):
            p,q,l,r,z=canonical(w,(s>>h)&m,(t>>h)&m)
            if (p,q) in pool:opts.append((pool[p,q][0],h,(p,q),l,r,z))
        val,h,k,l,r,z=max(opts);F,G=pool[k][1:];v=(x>>h)&m;U=F[v^l];V=G[shear(v^r,w,z)];Z=U.shape[1]
        # The unused bit supplies perturbations of the common projected initializer.
        ix=x&1 if h else x>>w;noise=rng.normal(size=(1,Z));U=U+.22*(1-2*ix[:,None])*noise;V=V+.22*(1-2*ix[:,None])*noise
        A.append(U);B.append(V);P.append(relation(L,s,t))
    U=torch.tensor(np.stack(A),dtype=torch.float32,device='cuda');V=torch.tensor(np.stack(B),dtype=torch.float32,device='cuda');g=torch.tensor(np.stack(P),device='cuda');b=len(U);best=torch.full((b,),-2.,device='cuda');res=[U.clone(),V.clone()];mom=[torch.zeros_like(U) for _ in range(4)];T=lambda x:x.transpose(-1,-2)
    for it in range(steps):
        u=U-(torch.logsumexp(1.6*U,1,keepdim=True)-np.log(n))/1.6;v=V-(torch.logsumexp(1.6*V,1,keepdim=True)-np.log(n))/1.6
        th=torch.tensor((.5,1,1.5) if it<steps//3 else (0,.5,1,1.5,2),device='cuda').reshape(-1,1,1,1)
        f=(u*th).exp();z=(v*(2-th)).exp();C=f@T(z)/Z;lo=C.masked_fill(~g,torch.inf).amin((0,2,3));keep=(lo>best)[:,None,None]&(it>=steps//3)
        best=torch.where(keep[:,0,0],lo,best);res=[torch.where(keep,a,d) for a,d in zip((u,v),res)];W=((lo[None,:,None,None]-C).clamp(max=0)/(.012*.055**(it/steps))).exp()*g
        du=(th*f*(W@z)).sum(0);dv=((2-th)*z*(T(W)@f)).sum(0)
        for j,(a,raw,d) in enumerate(zip((u,v),(U,V),(du,dv))):
            d-=((1.6*a).exp()/n)*d.sum(1,keepdim=True);d/=d.abs().amax((1,2),keepdim=True).clamp(min=1e-12);mm,vv=mom[2*j:2*j+2];mm.mul_(.9).add_(d,alpha=.1);vv.mul_(.99).addcmul_(d,d,value=.01);raw.addcdiv_(mm,vv.sqrt()+1e-8,value=.026*.07**(it/steps));raw-=raw.mean(1,keepdim=True)
    low=torch.full((b,),torch.inf,device='cuda')
    for e in np.linspace(0,2,21):low=torch.minimum(low,((res[0]*e).exp()@T((res[1]*(2-e)).exp())/Z).masked_fill(~g,torch.inf).amin((1,2)))
    return low.log2().cpu().numpy(),[z.cpu().numpy() for z in res]

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('L',type=int);p.add_argument('--count',type=int,default=100);p.add_argument('--steps',type=int,default=185);p.add_argument('--batch',type=int,default=2);p.add_argument('--seed',type=int,default=226);args=p.parse_args();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True;L=args.L;pool=parents(L-1);keys=extensions(L,pool)[:args.count]
    with open(HERE/f'extensions{L}.csv','w') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow(['L','s','t','proposed_log2_affinity']);
        for i in range(0,len(keys),args.batch):
            chunk=keys[i:i+args.batch];gain,(U,V)=fit(L,chunk,pool,args.steps,args.seed)
            for j,((s,t),r) in enumerate(zip(chunk,gain)):
                out.writerow([L,s,t,round(float(r),8)]);path=HERE/'tmp'/f'candidate-{L}-{s}-{t}.npz'
                if r>.00012 and (not path.exists() or float(np.load(path)['price'])<r):np.savez_compressed(path,F=U[j],G=V[j],price=r)
            f.flush()
