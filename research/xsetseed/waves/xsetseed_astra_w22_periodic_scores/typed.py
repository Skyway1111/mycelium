"""Endpoint potentials charge rare local-word classes in a separate rectangle pass."""
from argparse import ArgumentParser
import csv
import math
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
from graph import orbit,relation
from proofs import HERE,PRICE,DEN,ENT,freeze,certificate,logq,power_bounds

UNIT=4096

def potentials(cost,graph):
    from scipy.optimize import linear_sum_assignment
    n=len(graph);X=np.arange(n);cost=np.where(graph,cost,10**8);_,pair=linear_sum_assignment(cost);hit=cost[X,pair];assert hit.max()<10**8
    v=np.zeros(n,dtype=np.int32);D=cost-hit[:,None]
    for _ in range(n):
        new=np.minimum(v,(v[pair,None]+D).min(0))
        if np.array_equal(v,new):break
        v=new
    u=hit-v[pair];assert np.min(cost[graph]-(u[:,None]+v)[graph])>=0
    # Choose an integer gauge close to zero on both sides to keep powers small.
    j=int(np.rint((v.mean()-u.mean())/2));return u+j,v-j


def power(x):
    p=power_bounds();assert DEN//8==UNIT;e,r=divmod(int(x),UNIT);return Q(p[r],1<<42)*Q(2)**e


def best_rate(u,v):
    n=len(u);best=(Q(0),0)
    # The floating ranking only selects exponents. The actual rate is rounded outward below.
    def lm(w):
        a=w.max();return float(a+np.log2(np.exp2(w-a).mean()))
    hs=(1,2,3,4,6,8,12,16,24,32,48,64,96,128,192,256,384,512,1024)
    approx=[(-(lm(-h*u.astype(float)/UNIT)+lm(-h*v.astype(float)/UNIT))/(4+h),h) for h in hs]
    for _,h in sorted(approx,reverse=True)[:3]:
        P=[]
        for w in (u,v):
            values,counts=np.unique(w,return_counts=True);P.append(sum(int(c)*power(-h*int(k)) for k,c in zip(values,counts))/n)
        lower=-logq(P[0]*P[1])[1]/(4+h);best=max(best,(lower,h))
    return best


def evaluate(L,s,t,U,V,u=None,v=None,h=None):
    n=1<<L;D=np.zeros((n,n),dtype=np.int32);low,cut,E,tau=certificate(L,s,t,U,V,edge_prices=D);G=relation(L,s,t)
    if u is None:u,v=potentials(D,G);price,h=best_rate(u,v)
    else:
        assert u.dtype.kind in 'iu' and v.dtype.kind in 'iu' and u.shape==v.shape==(n,) and h>0
        assert np.min((D-u[:,None]-v)[G])>=0
        m=[sum(power(-h*int(x)) for x in w)/n for w in (u,v)];price=-logq(m[0]*m[1])[1]/(4+h)
    return price,max(cut,price),u,v,h,E


def main():
    p=ArgumentParser();p.add_argument('L',type=int);p.add_argument('--freeze',action='store_true');p.add_argument('--direct',action='store_true');p.add_argument('--output');args=p.parse_args();L=args.L
    directory=HERE/'scores';directory.mkdir(exist_ok=True);files=sorted((HERE/'tmp' if args.freeze else directory).glob(f'typed-{L}-*-*.npz'))
    if args.freeze and args.direct:files+=sorted((HERE/'tmp').glob(f'candidate-{L}-*-*.npz'))
    best={}
    for path in files:
        _,_,s,t=path.stem.split('-');s,t=int(s),int(t);dest=directory/f'typed-{L}-{s}-{t}.npz'
        if args.freeze:U,V=freeze(path);val,cut,u,v,h,E=evaluate(L,s,t,U,V)
        else:
            with np.load(path) as data:U,V,u,v,h=(data[x] for x in ('U','V','u','v','h'));h=int(h)
            val,cut,*_,E=evaluate(L,s,t,U,V,u,v,h)
        gain=(val*PRICE).__floor__()
        if gain<=0 or (s,t) in best and best[s,t][6]>=gain:continue
        best[s,t]=[L,s,t,len(orbit(L,s,t)),U.shape[1],E,gain,(cut*PRICE).__ceil__()]
        if args.freeze:np.savez_compressed(dest,U=U,V=V,u=u.astype(np.int32),v=v.astype(np.int32),h=h)
    with open(args.output or (HERE/f'typed-prices{L}.csv'),'w') as f:
        wr=csv.writer(f,lineterminator='\n');wr.writerow(['width','s','t','multiplicity','labels','edges','gain_microbits_floor','cut_microbits_ceil']);wr.writerows(best[k] for k in sorted(best))

if __name__=='__main__':main()
