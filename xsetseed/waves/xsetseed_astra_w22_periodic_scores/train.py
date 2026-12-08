"""Batched finite-label maximin score search. Its outputs are proposals only."""
import argparse
import csv
import os
from pathlib import Path
import time
import numpy as np
import torch
from graph import canonical, classes, period_keys, relation

HERE=Path(__file__).resolve().parent

def proposals(L,keys,Z,steps,seed,device,init,typed=False):
    n=1<<L
    graphs=np.stack([relation(L,*key) for key in keys]); g=torch.tensor(graphs,dtype=torch.float32,device=device)
    torch.manual_seed(seed); batch=len(g); trans=lambda x:x.transpose(-1,-2)
    normal=lambda x:x/(x.square().sum(-1,keepdim=True)+1e-10).sqrt()
    if init=='spectral':
        inv=g.sum(-1).rsqrt(); op=inv[:,:,None]*g*inv[:,None,:]
        rank=min(40,n-1)
        if n<=256:
            eig,U=torch.linalg.eigh(op);order=eig.abs().argsort(-1,descending=True)[:,1:rank+1]
            U=U.gather(2,order[:,None,:].expand(-1,n,-1));eig=eig.gather(1,order)
        else:
            sub=torch.randn(batch,n,rank+8,device=device)
            for _ in range(5):sub=torch.linalg.qr(op@(op@sub))[0]
            eig,B=torch.linalg.eigh(trans(sub)@op@sub); order=eig.abs().argsort(-1,descending=True)[:,1:rank+1]
            U=sub@B.gather(2,order[:,None,:].expand(-1,B.shape[1],-1));eig=eig.gather(1,order)
        U=U*inv[:,:,None];U-=U.mean(1,keepdim=True);U=normal(U*eig.abs()[:,None,:]**3)
        R=torch.randn(batch,U.shape[-1],Z//2,device=device);R=torch.cat([R,-R],-1)
        U,V=.9*(U@R),.9*((U*eig.sign()[:,None,:])@R)
    else:
        U=torch.randn(batch,n,Z,device=device)*.35; V=(g@U)/g.sum(-1,keepdim=True).sqrt()
    accum=[torch.zeros_like(U) for _ in range(4)];best=torch.full((batch,),-10.,device=device);res=[U.clone(),V.clone()]
    for it in range(steps):
        u=U-(torch.logsumexp(1.6*U,1,keepdim=True)-np.log(n))/1.6
        v=V-(torch.logsumexp(1.6*V,1,keepdim=True)-np.log(n))/1.6
        angles=(.5,1,1.5) if it<steps//2 else (0,.5,1,1.5,2)
        theta=torch.tensor(angles,device=device).reshape(-1,1,1,1)
        A=(u*theta).exp();B=(v*(2-theta)).exp();C=A@trans(B)/Z
        floor=C.masked_fill(~g.bool(),torch.inf).amin((0,2,3))
        temp=.02*.035**(it/steps)
        if typed:
            # Entropically regularized adverse coupling with approximately fair marginals.
            low=C.amin(0); logits=-low/max(.0035,temp); logits=logits.masked_fill(~g.bool(),-1e8)
            if it==0:beta=torch.zeros_like(logits[:,0,:])
            for _ in range(5):
                alpha=-torch.logsumexp(logits+beta[:,None,:],2);beta=-torch.logsumexp(logits+alpha[:,:,None],1)
            law=(logits+alpha[:,:,None]+beta[:,None,:]).exp(); floor=(law*low).sum((1,2))/n
            W=(1+(C-low).clamp(min=0)/temp).reciprocal().pow(3)*law
        else:W=((floor[None,:,None,None]-C).clamp(max=0)/temp).exp()*g
        better=(floor>best)[:,None,None] & (it>=steps//2)
        res=[torch.where(better,x,y) for x,y in zip((u,v),res)];best=torch.where(better[:,0,0],floor,best)
        du=(theta*A*(W@B)).sum(0);dv=((2-theta)*B*(trans(W)@A)).sum(0)
        for j,(x,raw,delta) in enumerate(zip((u,v),(U,V),(du,dv))):
            delta-=((1.6*x).exp()/n)*delta.sum(1,keepdim=True)
            delta/=delta.abs().amax((1,2),keepdim=True).clamp(min=1e-18)
            m,w=accum[2*j:2*j+2]; m.mul_(.9).add_(delta,alpha=.1);w.mul_(.99).addcmul_(delta,delta,value=.01)
            raw.addcdiv_(m,w.sqrt()+1e-8,value=.047*.09**(it/steps));raw-=raw.mean(1,keepdim=True)
    with torch.no_grad():
        floor=torch.full((batch,),torch.inf,device=device)
        for angle in np.linspace(0,2,33):
            A=(res[0]*angle).exp();B=(res[1]*(2-angle)).exp();C=A@trans(B)/Z
            floor=torch.minimum(floor,C.masked_fill(~g.bool(),torch.inf).amin((1,2)))
    return (best if typed else floor).log2().cpu().numpy(),[x.cpu().numpy() for x in res]


def main():
    cli=argparse.ArgumentParser();cli.add_argument('L',type=int);cli.add_argument('family',help='period, all, sparse, or s:t comma list');cli.add_argument('--typed',action='store_true');cli.add_argument('--labels',type=int,default=64);cli.add_argument('--steps',type=int,default=220);cli.add_argument('--batch',type=int,default=8);cli.add_argument('--seed',type=int,default=22);cli.add_argument('--device',default='cuda');cli.add_argument('--init',choices=['spectral','random'],default='spectral');cli.add_argument('--start',type=int,default=0);cli.add_argument('--stop',type=int);cli.add_argument('--log',type=Path);cli.add_argument('--directory',type=Path,default=HERE/'tmp');args=cli.parse_args()
    torch.set_num_threads(1)
    if args.device=='cuda':torch.backends.cuda.matmul.allow_tf32=True
    L=args.L
    if args.family=='period':keys=period_keys(L)
    elif args.family in ('all','sparse'):
        keys=sorted(classes(L))
        if args.family=='sparse':keys=[k for k in keys if sum(((v^(v>>1))&((1<<(L-2))-1)).bit_count() for v in k)<=2 or k[0]==k[1]]
    else:keys=[tuple(map(int,k.split(':'))) for k in args.family.split(',')]
    keys=keys[args.start:args.stop];args.directory.mkdir(exist_ok=True);f=args.log.open('w') if args.log else None
    out=csv.writer(f or __import__('sys').stdout,lineterminator='\n');out.writerow(['width','s','t','labels','steps','seed','min_log2_affinity'])
    for i in range(0,len(keys),args.batch):
        chunk=keys[i:i+args.batch];rates,(U,V)=proposals(L,chunk,args.labels,args.steps,args.seed,args.device,args.init,args.typed)
        for j,((s,t),rate) in enumerate(zip(chunk,rates)):
            out.writerow([L,s,t,args.labels,args.steps,args.seed,round(float(rate),8)])
            if rate>.00012:
                prefix='typed' if args.typed else 'candidate'
                path=args.directory/f'{prefix}-{L}-{s}-{t}.npz'
                if not path.exists() or float(np.load(path)['price'])<rate:np.savez_compressed(path,F=U[j],G=V[j],price=rate)
        (f or __import__('sys').stdout).flush()
    if f:f.close()

if __name__=='__main__':main()
