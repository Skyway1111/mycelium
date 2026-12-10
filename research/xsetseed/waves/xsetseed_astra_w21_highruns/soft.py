"""Integer witnesses for product filters with a public finite alphabet."""
from fractions import Fraction as Q
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w19_rectjoin'))
from bounds import logq
from markers import rows,raw_rows

BASE=32768
PROB=1<<16
LOG_SCALE=1<<29
SCORE_LOW,SCORE_HIGH=(5*x for x in logq(Q(BASE+1,BASE)))
SCORE_TICK=Q((LOG_SCALE*SCORE_LOW).__floor__(),LOG_SCALE)

def ceil_q(x):
    return -(-x.numerator//x.denominator)


def upper_powers(limit,negative=False):
    den,num=(BASE+1,BASE) if negative else (BASE,BASE+1)
    scale=1<<53
    out=[scale]
    for _ in range(limit):
        out.append((out[-1]*num+den-1)//den)
    return out


def check_norm(scores):
    # Integer upper bounds on (1+1/BASE)^(8*score), scaled by 2**53.
    positive=upper_powers(max(0,8*int(scores.max())))
    negative=upper_powers(max(0,-8*int(scores.min())),True)
    cap=(1<<53)*len(scores)
    for col in scores.T:
        total=sum(positive[8*int(x)] if x>=0 else negative[-8*int(x)] for x in col)
        assert total<=cap, 'column exceeds its 8/5 moment allowance'


@cache
def entropy_word(k,alphabet):
    return ceil_q(LOG_SCALE*logq(Q(k*alphabet,PROB))[1])


def edge_distributions(A,B):
    # Floating point only proposes integer laws. All supplied laws are checked below.
    scale=5*np.log1p(1/BASE)
    low=np.zeros(len(A));high=np.full(len(A),2.)
    for _ in range(31):
        mid=(low+high)/2
        weight=np.exp(((A-B)*mid[:,None]+2*B)*scale)
        rising=((A-B)*weight).sum(1)>=0
        high=np.where(rising,mid,high);low=np.where(rising,low,mid)
    weight=np.exp(((A-B)*((low+high)/2)[:,None]+2*B)*scale)
    weight/=weight.sum(1)[:,None]
    ideal=(PROB-A.shape[1])*weight
    counts=1+np.floor(ideal).astype(np.int64)
    order=np.argsort(ideal-np.floor(ideal),axis=1)[:,::-1]
    for i,add in enumerate(PROB-counts.sum(1)):
        counts[i,order[i,:add]]+=1
    assert np.all(counts>0) and np.all(counts.sum(1)==PROB)
    return counts


def edges(L,s,t):
    graph=rows(L,s,t);assert graph==raw_rows(L,s,t)
    return np.array([(x,y) for x,mask in enumerate(graph) for y in range(1<<L) if mask>>y&1]).T


@cache
def library(L,s=0,t=0):
    file=HERE/f'scores-{L}-{s}-{t}.npz'
    with np.load(file) as f:
        U=f['left'].astype(np.int64);V=f['right'].astype(np.int64);laws=f['counts']
    assert U.shape==V.shape and len(U)==1<<L
    check_norm(U);check_norm(V)
    N=len(U);Z=U.shape[1];xs,ys=edges(L,s,t)
    assert laws.dtype==np.uint16 and laws.shape==(len(xs),Z)
    assert np.all(laws>0) and np.all(laws.sum(1,dtype=np.int64)==PROB)
    tau=np.full((N,N),-1,dtype=np.int64)
    gain=None
    for start in range(0,len(xs),1024):
        x,y=xs[start:start+1024],ys[start:start+1024]
        A,B=U[x],V[y];P=laws[start:start+len(x)].astype(np.int64)
        score=np.minimum((P*A).sum(1),(P*B).sum(1))
        assert int(score.min())>=0
        tau[x,y]=score
        unique,reverse=np.unique(P,return_inverse=True)
        entropy=np.array([entropy_word(int(k),Z) for k in unique],dtype=np.int64)[reverse].reshape(P.shape)
        H=(P*entropy).sum(1)
        # Lower round at a common fixed denominator before taking the minimum.
        factor=(LOG_SCALE*SCORE_LOW).__floor__()
        positive=np.minimum(2*score*factor-H,2*score*factor//5)
        v=Q(int(positive.min()),PROB*LOG_SCALE)
        gain=v if gain is None else min(gain,v)
    return U,V,tau,gain,len(xs)


def write_certificate(L,s,t,U,V):
    for scores in (U,V):check_norm(scores)
    xs,ys=edges(L,s,t)
    counts=np.empty((len(xs),U.shape[1]),dtype=np.uint16)
    for start in range(0,len(xs),1024):
        x,y=xs[start:start+1024],ys[start:start+1024]
        counts[start:start+len(x)]=edge_distributions(U[x],V[y])
    with TemporaryDirectory(dir=HERE) as tmp:
        path=Path(tmp)/'scores.npz'
        np.savez_compressed(path,left=U,right=V,counts=counts)
        path.replace(HERE/f'scores-{L}-{s}-{t}.npz')
    library.cache_clear()


def freeze(L,s,t):
    with np.load(HERE/f'candidate-{L}-{s}-{t}.npz') as f:
        tables=[np.floor(f[key]/(5*np.log1p(1/BASE))).astype(np.int32)-1 for key in ('F','G')]
    write_certificate(L,s,t,*tables)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('keys',nargs='+',help='width,first,second')
    p.add_argument('--freeze',action='store_true')
    args=p.parse_args()
    print('width,first,second,centers,edges,gain_lower,min_tau,max_tau')
    for part in args.keys:
        L,s,t=map(int,part.split(','))
        if args.freeze:freeze(L,s,t)
        U,V,tau,gain,E=library(L,s,t)
        true=tau[tau>=0]
        print(L,s,t,U.shape[1],E,f'{(gain*10**10).__floor__()/10**10:.10f}',
              f'{float(int(true.min())*SCORE_LOW/PROB):.7f}',
              f'{float(int(true.max())*SCORE_HIGH/PROB):.7f}',sep=',',flush=True)


if __name__=='__main__':main()
