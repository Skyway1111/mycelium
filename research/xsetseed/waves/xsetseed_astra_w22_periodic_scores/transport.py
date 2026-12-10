"""Integer certificates for asymmetric score thresholds and three marginal type tests."""
import csv
from argparse import ArgumentParser
from fractions import Fraction as Q
import numpy as np
from graph import relation,orbit
from proofs import HERE,PROB,DEN,ENT,PRICE,norm,log_counts,freeze,logq
from typed import potentials,best_rate,power,UNIT


def local_data(L,s,t,U,V):
    assert U.shape==V.shape and len(U)==1<<L and max(np.abs(U).max(),np.abs(V).max())<10**6 and norm(U) and norm(V)
    U=U.astype(np.int64);V=V.astype(np.int64);Z=U.shape[1];logs=log_counts(Z);G=relation(L,s,t);x,y=np.where(G);size=len(U);allD=np.zeros((3,size,size),dtype=np.int32);cut=0
    # A common denominator of 4*PROB*ENT represents all three edge benefits.
    common=4*PROB*ENT;raw=np.empty((len(x),3),dtype=np.int64)
    for i in range(0,len(x),1024):
        u,v=x[i:i+1024],y[i:i+1024];f,g=U[u],V[v];l=(f+g)*(5/DEN);w=np.exp2(l);w/=w.sum(1,keepdims=True);ideal=w*(PROB-Z);fl=np.floor(ideal).astype(np.int64);q=fl+1;rem=PROB-q.sum(1);order=np.argsort(fl-ideal,axis=1)
        np.put_along_axis(q,order,np.take_along_axis(q,order,axis=1)+(np.arange(Z)<rem[:,None]),axis=1);assert np.all(q.sum(1)==PROB) and q.min()>0
        # il/ir are expected integer score units scaled to PROB*ENT, without the factor five.
        il=(q*f).sum(1)*(ENT//DEN);ir=(q*g).sum(1)*(ENT//DEN);H=(q*logs[q]).sum(1)
        dL=8*(4*il+ir)-4*H;dR=8*(il+4*ir)-4*H;d0=8*(il+ir)-H
        for j,d in enumerate((dL,dR,d0)):allD[j,u,v]=d//(common//UNIT)
        # For the cut upper use H>=0, or the exact outward entropy lower bound H_lo.
        # log_counts exceeds the true log by less than 3/ENT (see fixed-point lemma).
        # Using H>=0 also works independently of that accuracy.
        shift=np.maximum(8*np.maximum(il,ir),8*(il+ir));cut=max(cut,int(shift.max()))
        raw[i:i+len(u)]=np.stack([il,ir,H],axis=1)
    return G,allD,Q(cut,common),raw


def check(L,s,t,U,V,us=None,vs=None,hs=None):
    G,D,cut,raw=local_data(L,s,t,U,V);prices=[];a=[];b=[];exps=[]
    for j,tab in enumerate(D):
        if us is None:u,v=potentials(tab,G);p,h=best_rate(u,v)
        else:
            u,v,h=us[j].astype(np.int64),vs[j].astype(np.int64),int(hs[j]);assert h>0 and u.shape==v.shape==(len(U),) and np.min((tab-u[:,None]-v)[G])>=0
            moments=[sum(power(-h*int(x)) for x in w)/len(w) for w in (u,v)];p=-logq(moments[0]*moments[1])[1]/(4+h)
        a.append(u);b.append(v);exps.append(h);prices.append(p)
    # Identical exponents and potentials are allowed for different cuts.
    return min(prices),max(cut,min(prices)),np.array(a),np.array(b),np.array(exps),int(G.sum())


def main():
    p=ArgumentParser();p.add_argument('L',type=int);p.add_argument('--freeze',action='store_true');p.add_argument('--also-direct',action='store_true');p.add_argument('--output');args=p.parse_args();L=args.L;directory=HERE/'scores';directory.mkdir(exist_ok=True)
    files=sorted((HERE/'tmp' if args.freeze else directory).glob(f'transport-{L}-*-*.npz'))
    if args.freeze and args.also_direct:files+=sorted((HERE/'tmp').glob(f'candidate-{L}-*-*.npz'))
    best={}
    for path in files:
        _,_,s,t=path.stem.split('-');s,t=int(s),int(t)
        if args.freeze:U,V=freeze(path);val,cut,u,v,h,E=check(L,s,t,U,V)
        else:
            with np.load(path) as f:U,V,u,v,h=[f[k] for k in ('U','V','u','v','h')]
            val,cut,*_,E=check(L,s,t,U,V,u,v,h)
        g=(val*PRICE).__floor__()
        if g<=0 or (s,t) in best and best[s,t][6]>=g:continue
        best[s,t]=[L,s,t,len(orbit(L,s,t)),U.shape[1],E,g,(cut*PRICE).__ceil__()]
        if args.freeze:np.savez_compressed(directory/f'transport-{L}-{s}-{t}.npz',U=U,V=V,u=u.astype(np.int32),v=v.astype(np.int32),h=h.astype(np.int32))
    with open(args.output or HERE/f'transport-prices{L}.csv','w') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['width','s','t','multiplicity','labels','edges','gain_microbits_floor','cut_microbits_ceil']);writer.writerows(best[k] for k in sorted(best))

if __name__=='__main__':main()
