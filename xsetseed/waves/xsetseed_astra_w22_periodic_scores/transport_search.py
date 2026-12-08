"""Optimize three type-averaged reporting costs with separate adversarial couplings."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import numpy as np
import torch
from graph import relation,classes,period_keys
from train import HERE


def fit(L,pairs,Z,iters,seed):
    n=1<<L;torch.manual_seed(seed);A=torch.tensor(np.stack([relation(L,*k) for k in pairs]),device='cuda');adj=A.float();b=len(pairs)
    inv=adj.sum(-1).rsqrt();P=inv[:,:,None]*adj*inv[:,None,:];rank=min(28,n-2)
    if n<=256:ev,S=torch.linalg.eigh(P)
    else:
        H=torch.randn(b,n,rank+8,device='cuda');
        for _ in range(4):H=torch.linalg.qr(P@(P@H))[0]
        ev,B=torch.linalg.eigh(H.transpose(1,2)@P@H);S=H@B
    ids=ev.abs().argsort(-1,descending=True)[:,1:rank+1];S=S.gather(2,ids[:,None,:].expand(-1,n,-1));ev=ev.gather(1,ids);S*=inv[:,:,None];S-=S.mean(1,keepdim=True);S*=ev.abs()[:,None,:]**3;S/=S.square().sum(2,keepdim=True).sqrt().clamp(min=1e-9)
    R=torch.randn(b,rank,Z//2,device='cuda');R=torch.cat((R,-R),-1);U=(.65*(S@R)).requires_grad_();V=(.65*((S*ev.sign()[:,None,:])@R)).requires_grad_();opt=torch.optim.Adam([U,V],lr=.035)
    beta=torch.zeros((3,b,n),device='cuda');res=[U.detach().clone(),V.detach().clone()];best=torch.full((b,),-2.,device='cuda');T=lambda x:x.transpose(-1,-2)
    for k in range(iters):
        u=U-(torch.logsumexp(1.6*U,1,keepdim=True)-np.log(n))/1.6;v=V-(torch.logsumexp(1.6*V,1,keepdim=True)-np.log(n))/1.6
        f=u.exp();g=v.exp();C=f@T(g);left=((f*u)@T(g))/C;right=(f@T(g*v))/C;z=(C/Z).log();dj=torch.stack([z+.6*(left-right),z-.6*(left-right),(z+.6*(left+right))/4])
        with torch.no_grad():
            temp=.013*.08**(k/iters); logits=(-dj.detach()/temp).masked_fill(~A,-1e9)
            for _ in range(4):
                alpha=-torch.logsumexp(logits+beta[:,:,None,:],3);beta=-torch.logsumexp(logits+alpha[:,:,:,None],2)
            law=(logits+alpha[:,:,:,None]+beta[:,:,None,:]).exp();val=(law*dj).sum((2,3))/n;lo=val.amin(0)
            update=(lo>best)[:,None,None]&(k>iters//3);best=torch.where(update[:,0,0],lo,best);res=[torch.where(update,x.detach(),y) for x,y in zip((u,v),res)];mix=torch.softmax(-val/max(.001,temp),dim=0)
        opt.zero_grad(set_to_none=True);loss=-(law*dj*mix[:,:,None,None]).sum()/n;loss.backward();opt.param_groups[0]['lr']=.032*.09**(k/iters);opt.step()
    return best.cpu().numpy()/np.log(2),[x.detach().cpu().numpy() for x in res]

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('L',type=int);p.add_argument('family');p.add_argument('--labels',type=int,default=64);p.add_argument('--steps',type=int,default=400);p.add_argument('--batch',type=int,default=8);p.add_argument('--seed',type=int,default=225);p.add_argument('--log',required=True);args=p.parse_args();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True;L=args.L
    if args.family=='all':pairs=sorted(classes(L))
    elif args.family=='period':pairs=period_keys(L)
    elif args.family=='sparse':pairs=[k for k in sorted(classes(L)) if sum(((v^(v>>1))&((1<<(L-2))-1)).bit_count() for v in k)<=3 or k[0]==k[1]]
    else:pairs=[tuple(map(int,z.split(':'))) for z in args.family.split(',')]
    with open(args.log,'w') as file:
        out=csv.writer(file,lineterminator='\n');out.writerow(['width','s','t','labels','steps','proposal'])
        for i in range(0,len(pairs),args.batch):
            chunk=pairs[i:i+args.batch];r,(U,V)=fit(L,chunk,args.labels,args.steps,args.seed)
            for j,((s,t),rate) in enumerate(zip(chunk,r)):
                out.writerow([L,s,t,args.labels,args.steps,round(float(rate),8)])
                if rate>.00005:
                    path=HERE/'tmp'/f'transport-{L}-{s}-{t}.npz'
                    if not path.exists() or float(np.load(path)['price'])<rate:np.savez_compressed(path,F=U[j],G=V[j],price=rate)
            file.flush()
