"""Price all physical affine classes and select disjoint windows within the visible budget."""
from functools import cache
from pathlib import Path
from fractions import Fraction as Q
import csv
import sys
from graph import canonical,orbit
from proofs import HERE,PRICE

W21=HERE.parent/'xsetseed_astra_w21_highruns'
sys.path.insert(0,str(W21))
from geometry import shifts

@cache
def legacy():
    import catalogue
    out={}
    for (L,s,t),(gain,spec) in catalogue.patterns().items():
        kind,k,good,E=spec
        _,side,area,diff=catalogue.costs(kind,L,k,E)
        key=(L,*canonical(L,s,t)[:2])
        g,c=int(gain*PRICE),((side-area)*PRICE/4).__ceil__()
        if key not in out or (g,-c)>out[key][:2]:
            out[key]=(g,-c,s,t,spec,diff)
    return out

@cache
def offers():
    out={}
    entries=[(f,kind) for kind,pat in (('score','prices[0-9]*.csv'),('typed','typed-prices[0-9]*.csv'),('transport','transport-prices[0-9]*.csv')) for f in sorted(HERE.glob(pat))]
    for f,kind in entries:
        for r in csv.DictReader(f.open()):
            L,s,t,g,c=(int(r[k]) for k in ('width','s','t','gain_microbits_floor','cut_microbits_ceil'))
            if g>out.get((L,s,t),(0,))[0]:out[L,s,t]=(g,c,kind)
    # The three original normalized tables already have independently verified prices.
    from iid import reference,score_cut,gray_cost
    for L in (7,8,9):
        p=(int(reference(L)[3]*PRICE),int((score_cut(L)*PRICE).__ceil__()),'prior')
        if p[0]>out.get((L,0,0),(0,))[0]:out[L,0,0]=p
    for L in (10,11,12):
        gain,cut=gray_cost(L);p=(int(gain*PRICE),int((cut*PRICE).__ceil__()),'gray')
        if p[0]>out.get((L,0,0),(0,))[0]:out[L,0,0]=p
    for key,(gain,charge,*_) in legacy().items():
        if gain>out.get(key,(0,))[0]:out[key]=(gain,-charge,'legacy')
    return out


def choose(n,G):
    a,b=shifts(n);end=62*n//1600
    if end<7:return []
    E=offers();widths=sorted({key[0] for key in E});best=[0]*(end+1);last=[None]*(end+1)
    for j in range(1,end+1):
        best[j]=best[j-1]
        for L in widths:
            h=j-L
            if h<0:break
            mask=(1<<L)-1;s=(G>>h)&mask;t=(G>>(a+h))&mask;k=(L,*canonical(L,s,t)[:2]);p=E.get(k)
            if p and best[h]+p[0]>best[j]:best[j]=best[h]+p[0];last[j]=(h,L,*k[1:])
    items=[];j=end
    while j:
        if last[j]:items.append(last[j]);j=last[j][0]
        else:j-=1
    items.reverse();cost=sum(E[tuple(item[1:])][1] for item in items);limit=(n-2*b-end)*PRICE-Q(a*PRICE,4)
    if cost>limit:
        # Exact knapsack over upward-rounded 1/128-bit charges.
        import numpy as np
        cap=max(0,int(128*limit//PRICE));dp=np.zeros((end+1,cap+1),dtype=np.int64);prev=np.zeros((end+1,cap+1),dtype=np.uint8)
        for j in range(1,end+1):
            dp[j]=dp[j-1]
            for L in widths:
                h=j-L
                if h<0:break
                m=(1<<L)-1;s,t=canonical(L,(G>>h)&m,(G>>(a+h))&m)[:2];p=E.get((L,s,t))
                if not p:continue
                weight=(128*p[1]+PRICE-1)//PRICE
                if weight>cap:continue
                v=dp[h,:cap-weight+1]+p[0];take=v>dp[j,weight:];dp[j,weight:][take]=v[take];prev[j,weight:][take]=L
        items=[];j=end
        while j:
            L=int(prev[j,cap])
            if not L:j-=1;continue
            h=j-L;m=(1<<L)-1;s,t=canonical(L,(G>>h)&m,(G>>(a+h))&m)[:2];items.append((h,L,s,t));cap-=(128*E[L,s,t][1]+PRICE-1)//PRICE;j=h
        items.reverse()
    return [(h,L) for h,L,_,_ in items]


def write():
    catalog=offers();bound=Q(0);freq={}
    for (L,a,b),(p,c,kind) in sorted(catalog.items()):
        orbit0=orbit(L,a,b);bound+=Q(c*len(orbit0),4**L*PRICE);freq[L]=freq.get(L,0)+len(orbit0)
        for s,t in orbit0:print(L,s,t,p,((128*c+PRICE-1)//PRICE*PRICE+127)//128)
    print('coverage',freq,'all-occurrence charge/T',float(Q(62,25)*bound),'exact',Q(62,25)*bound,file=sys.stderr)

if __name__=='__main__':write()
