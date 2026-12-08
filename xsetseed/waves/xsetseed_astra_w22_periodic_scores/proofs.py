"""Exact arithmetic for the literal cover and the trained finite score dictionaries."""
import argparse
import csv
from fractions import Fraction as Q
from functools import cache
import json
from pathlib import Path
import sys
import numpy as np
from graph import relation,orbit

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w19_rectjoin'))
from bounds import logq

PROB=65536
DEN=32768
ENT=1<<26
PRICE=10**6


def literal(L,path=None):
    doc=json.loads((Path(path) if path else HERE/f'literal-{L}.json').read_text());assert doc['L']==L;n=1<<L;d=doc['denominator'];g=relation(L,0,0)
    K=np.zeros((n,n),dtype=np.int64);a=b=c=0;rects=[]
    for left,right,k in doc['rectangles']:
        A,B=(np.flatnonzero(np.unpackbits(np.frombuffer(bytes.fromhex(h),dtype=np.uint8))) for h in (left,right));assert k>0
        for s,t in [(A,B),(B,A)]:
            K[np.ix_(s,t)]+=k;a+=len(s)*k;b+=len(t)*k;c+=len(s)*len(t)*k;rects.append((s,t,k))
    assert K[g].min()>=d and a==b
    alpha=Q(a,d*n);beta=Q(c,d*n*n);obj=alpha**3*beta;assert obj<1
    return rects,obj,alpha,beta,d,int(K[g].min()),int(g.sum())


@cache
def power_bounds():
    # ceil(2^(r/(DEN/8)) * 2^42). Check only the root, then multiply outward.
    div=DEN//8;K=42;unit=1<<K;step=int(np.exp2(1/div)*unit)+1
    assert (step-1)**div<1<<(K*div+1)<=step**div
    powers=[unit]
    for _ in range(div-1):powers.append((powers[-1]*step+unit-1)//unit)
    return powers


def norm(U):
    p=power_bounds();K=42;div=DEN//8
    def ceil_power(u):
        e,r=divmod(int(u),div)
        return p[r]<<e if e>=0 else (p[r]+(1<<-e)-1)>>-e
    lo,hi=int(U.min()),int(U.max());table=np.array([ceil_power(i) for i in range(lo,hi+1)],dtype=np.int64)
    assert int(table.max())*len(U)<1<<63
    return bool(np.all(table[U-lo].sum(0)<=len(U)*(1<<K)))


@cache
def log_counts(Z):
    # A fixed-point upper logarithm by repeated upward-rounded squaring.
    # Every positive count is at least one, so normalization is exact initially.
    unit=1<<54;bits=ENT.bit_length()-1;values=np.zeros(PROB+1,dtype=np.int64)
    for k in range(1,PROB+1):
        m=k*Z;level=m.bit_length()-1;x=m<<(54-level);frac=0
        for _ in range(bits):
            x=(x*x+unit-1)//unit;frac*=2
            if x>=2*unit:x=(x+1)//2;frac+=1
        values[k]=(level-16)*ENT+frac+1
    return values


def law(U,V):
    # The numerical search only proposes a positive, exactly normalized law.
    low=np.zeros(len(U));hi=np.full(len(U),2.);diff=(U-V)*((5*np.log(2))/DEN);base=V*((10*np.log(2))/DEN)
    for _ in range(15):
        theta=(low+hi)/2;W=np.exp(base+theta[:,None]*diff);rise=(diff*W).sum(1)>=0
        hi=np.where(rise,theta,hi);low=np.where(rise,low,theta)
    W=np.exp(base+((low+hi)/2)[:,None]*diff);W/=W.sum(1,keepdims=True)
    ideal=(PROB-U.shape[1])*W;floor=np.floor(ideal).astype(np.int64);q=1+floor
    rem=PROB-q.sum(1);order=np.argsort(floor-ideal,axis=1);increment=np.arange(q.shape[1])<rem[:,None]
    np.put_along_axis(q,order,np.take_along_axis(q,order,axis=1)+increment,axis=1)
    assert q.min()>0 and np.all(q.sum(1)==PROB)
    return q


def certificate(L,s,t,U,V,want_scores=False,edge_prices=None):
    assert U.shape==V.shape and len(U)==1<<L and U.ndim==2
    assert U.dtype.kind in 'iu' and V.dtype.kind in 'iu' and int(max(np.abs(U).max(),np.abs(V).max()))<10**6
    assert norm(U) and norm(V);U=U.astype(np.int64);V=V.astype(np.int64);Z=U.shape[1];logs=log_counts(Z)
    adj=relation(L,s,t);x,y=np.where(adj);E=len(x);lowest=1<<62;highest=0;tau=np.full(adj.shape,-1,np.int64) if want_scores else None
    for i in range(0,E,1024):
        v,w=x[i:i+1024],y[i:i+1024];A,B=U[v],V[w];q=law(A,B)
        sumU=np.minimum((q*A).sum(1),(q*B).sum(1));H=(q*logs[q]).sum(1)
        # All bounds below have the common denominator PROB*ENT. 5*sumU/(PROB*DEN) is tau.
        gain=np.minimum(10*sumU*(ENT//DEN)-H,2*sumU*(ENT//DEN));lowest=min(lowest,int(gain.min()));highest=max(highest,int(sumU.max()))
        if want_scores:tau[v,w]=sumU
        if edge_prices is not None:edge_prices[v,w]=gain//(PROB*(ENT//4096))
    return Q(lowest,PROB*ENT),Q(2*highest,PROB*DEN),E,tau


def freeze(path):
    with np.load(path,allow_pickle=False) as f:
        uv=[np.floor(f[key].astype(float)*(DEN/(5*np.log(2)))).astype(np.int32)-1 for key in ('F','G')]
    for U in uv:
        while not norm(U):U-=1
    return uv


def main():
    cli=argparse.ArgumentParser();cli.add_argument('--freeze',action='store_true');cli.add_argument('--literal',type=int);cli.add_argument('--literal-file');cli.add_argument('--width',type=int);cli.add_argument('--output',default='prices.csv');args=cli.parse_args()
    if args.literal:
        r,o,a,b,d,low,E=literal(args.literal,args.literal_file);print('directed rectangles,alpha,beta,objective,covered_edges,minimum_multiplicity');print(len(r),a,b,o,E,Q(low,d),sep=',');return
    dirs=HERE/'scores';dirs.mkdir(exist_ok=True)
    files=sorted((HERE/'tmp' if args.freeze else dirs).glob(('candidate-' if args.freeze else 'score-')+(str(args.width) if args.width else '*')+'-*-*.npz'))
    with (HERE/args.output).open('w') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow(['width','s','t','multiplicity','labels','edges','gain_microbits_floor','cut_microbits_ceil']);f.flush()
        for path in files:
            L,s,t=map(int,path.stem.split('-')[1:]);
            if args.freeze:U,V=freeze(path)
            else:
                with np.load(path,allow_pickle=False) as z:U,V=z['U'],z['V']
            gain,cut,E,_=certificate(L,s,t,U,V)
            g=(gain*PRICE).__floor__()
            if g<=0:continue
            if args.freeze:np.savez_compressed(dirs/f'score-{L}-{s}-{t}.npz',U=U,V=V)
            out.writerow([L,s,t,len(orbit(L,s,t)),U.shape[1],E,g,(cut*PRICE).__ceil__()]);f.flush()

if __name__=='__main__':main()
