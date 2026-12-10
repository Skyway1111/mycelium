"""Rational renewal reward and budget of all window choices in the reporter."""
from fractions import Fraction as Q
from functools import cache
from itertools import product
from iid import templates,reference,score_cut,block_cost,choose,shifts,GRAY_WIDTHS,gray_cost
from catalogue import costs,patterns


def stationary(P):
    m=len(P)
    A=[[P[c][r]-int(c==r) for c in range(m)]+[Q(0)] for r in range(m-1)]
    A.append([Q(1)]*m+[Q(1)])
    for i in range(m):
        j=next(j for j in range(i,m) if A[j][i])
        A[i],A[j]=A[j],A[i];pivot=A[i][i];A[i]=[x/pivot for x in A[i]]
        for j in range(m):
            if j!=i:
                k=A[j][i];A[j]=[x-k*y for x,y in zip(A[j],A[i])]
    return [row[-1] for row in A]


@cache
def window_rate(L,extra):
    # The first L-extra columns are the same joint symbol. At extra=2
    # the first exit changes both lanes, and the second following site is free.
    rates=[]
    for u,last in product(range(4),repeat=2):
        symbols=[u]*(L-extra)+([u^3] if extra==2 else [])+([last] if extra else [])
        s=sum((v&1)<<i for i,v in enumerate(symbols));t=sum((v>>1)<<i for i,v in enumerate(symbols))
        k=(L,s,t);direct=patterns().get(k,(Q(0),None))[0]
        midpoint=reference(L)[3] if L in templates() else gray_cost(L)[0] if L in GRAY_WIDTHS else Q(0)
        rates.append(max(direct,midpoint))
    return min(rates)


def lower():
    widths=range(7,17);length=Q(62,25)
    P=[[Q(0)]*3 for _ in range(3)];counts=[{} for _ in range(3)];rewards=[{} for _ in range(3)]
    tail=max(widths)+2
    for c in range(3):
        for r in range(1,tail+1):
            mass=Q(3,4**r) if r<tail else Q(1,4**(r-1))
            for extra,exit_mass in ((1,Q(2,3)),(2,Q(1,3))):
                opts=[(window_rate(L,max(0,L+c-r)),-L) for L in widths if L<=r-c+extra]
                gain,negL=max(opts+[(Q(0),0)])
                L=-negL;next_c=max(0,c+L-r)
                probability=mass*exit_mass
                P[c][next_c]+=probability
                if L:
                    counts[c][L]=counts[c].get(L,0)+probability
                    rewards[c][L]=rewards[c].get(L,0)+probability*gain
    pi=stationary(P);assert all(sum(row)==1 for row in P) and sum(pi)==1
    def avg(data,L):return length*Q(3,4)*sum(pi[c]*data[c].get(L,0) for c in range(3))
    gain=sum(avg(rewards,L) for L in widths)
    budget=sum(Q(32,4**L)*score_cut(L) for L in templates())
    budget+=sum(Q(32,4**L)*gray_cost(L)[1] for L in GRAY_WIDTHS)
    price_ceiling=sum(Q(32,4**L)*reference(L)[3] for L in templates())
    price_ceiling+=sum(Q(32,4**L)*gray_cost(L)[0] for L in GRAY_WIDTHS)
    for (L,s,t),(gain_literal,spec) in patterns().items():
        kind,k,good,E=spec
        _,side,area,_=costs(kind,L,k,E)
        budget+=(side-area)/(4**(L+1))
        price_ceiling+=gain_literal/4**L
    charge=length*budget
    assert charge<Q(1,50)
    print('width,windows_per_T,contribution_per_T')
    for L in widths:
        if avg(counts,L):print(L,f'{float(avg(counts,L)):.12f}',f'{float(avg(rewards,L)):.12f}',sep=',')
    print('stationary',*(str(p) for p in pi))
    print('limiting lower bound',f'{float(gain):.12f}','exact',gain)
    print('DP cut increment upper per T',f'{float(charge):.12f}')
    print('greedy consumed width per T',f'{float(sum(L*avg(counts,L) for L in widths)):.12f}')
    assert length*price_ceiling<Q(1,1000)
    print('sum of all offered prices upper per T',f'{float(length*price_ceiling):.12f}')
    return gain


def plan_check():
    from random import Random
    from midpoint import normalization
    norm=set()
    for s,t in product(range(128),repeat=2):
        try:normalization(s,t,7)
        except ValueError:continue
        norm.add((s,t))
    assert len(norm)==32
    literal=patterns()
    assert all(any(((s>>h)&127,(t>>h)&127) in norm for h in range(L-6)) for L,s,t in literal)
    nonconstant=sum(s not in (0,(1<<L)-1) or t not in (0,(1<<L)-1) for L,s,t in literal)
    print('literal patterns',len(literal),'nonconstant',nonconstant,'all contain a normalized seven-bit window')
    n=64000;G=Random(211).getrandbits(n);a,b=shifts(n);end=62*n//1600
    blocks=choose(n,G);last=0;cut=Q(a,4)
    for item in blocks:
        h,L,*_=item
        assert last<=h and h+L<=end
        last=h+L;cut+=block_cost(item)[1]
    assert blocks and int(cut)+end<=n-2*b
    print('planning width',n,'visible sites',end,'blocks',len(blocks),'occupied',sum(i[1] for i in blocks),
          'maximum cut',f'{float(cut):.7f}')


if __name__=='__main__':
    from argparse import ArgumentParser
    cli=ArgumentParser();cli.add_argument('--plan',action='store_true')
    if cli.parse_args().plan:plan_check()
    else:lower()
