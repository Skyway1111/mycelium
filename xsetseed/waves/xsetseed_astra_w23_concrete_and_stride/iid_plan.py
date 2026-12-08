"""Select disjoint, cut-feasible dictionary intervals over the certified visible iid span."""
from fractions import Fraction
from itertools import combinations
import random

from bulk_price import W22
from graph import canonical
import planner


def schedule(ends, capacity):
    # Maximize price at each prefix and use the cheaper of two equally priced plans.
    dp=[(0,0,None)]
    for options in ends[1:]:
        best=dp[-1]
        for h,L,p,cost in options:
            gain,neg,prior=dp[h]
            key=(gain+p,neg-cost)
            if key>best[:2]:
                best=(*key,(h,L,prior))
        dp.append(best)
    if -dp[-1][1]<=capacity:
        node=dp[-1][2]
    else:
        # Exact Pareto frontiers. The number of integer costs is polynomial in word width.
        fronts=[[(0,0,None)]]
        for j,options in enumerate(ends[1:],1):
            by_cost={c:(g,p) for c,g,p in fronts[-1]}
            for h,L,p,cost in options:
                for before,gain,prior in fronts[h]:
                    c=before+cost
                    if c>capacity:break
                    if gain+p>by_cost.get(c,(-1,None))[0]:
                        by_cost[c]=(gain+p,(h,L,prior))
            keep=[]
            for c,(g,path) in sorted(by_cost.items()):
                if not keep or g>keep[-1][1]:keep.append((c,g,path))
            fronts.append(keep)
        node=fronts[-1][-1][2]
    selected=[]
    while node:
        h,L,node=node
        selected.append((h,L))
    return selected[::-1]


def choose(n,G):
    a,b=planner.shifts(n)
    end=49687*n//(20000*64)
    if end<7:return []
    cap=(Fraction(n-2*b-end)-Fraction(a,4))*10**6
    catalog=planner.offers();widths=sorted({L for L,_,_ in catalog})
    ends=[[] for _ in range(end+1)]
    for j in range(1,end+1):
        for L in widths:
            h=j-L
            if h<0:break
            mask=(1<<L)-1
            s,t=canonical(L,G>>h & mask,G>>(a+h) & mask)[:2]
            offer=catalog.get((L,s,t))
            if offer:
                ends[j].append((h,L,offer[0],offer[1]))
    return schedule(ends,max(0,int(cap)))


def check():
    rng=random.Random(63279)
    total=0
    for _ in range(64):
        ends=[[] for _ in range(9)]
        for j in range(2,9):
            for L in range(2,min(j,4)+1):
                if rng.randrange(2):ends[j].append((j-L,L,rng.randrange(1,45),rng.randrange(1,19)))
        words=[w for row in ends for w in row]
        for cap in (0,8,17,32,50):
            chosen=set(schedule(ends,cap))
            actual=[w for w in words if w[:2] in chosen]
            assert sum(c for h,L,p,c in actual)<=cap
            best=0
            for count in range(1,5):
                for subset in combinations(words,count):
                    if sum(w[3] for w in subset)>cap:continue
                    intervals=sorted((w[0],w[0]+w[1]) for w in subset)
                    if all(a[1]<=b[0] for a,b in zip(intervals,intervals[1:])):
                        best=max(best,sum(w[2] for w in subset))
            assert sum(w[2] for w in actual)==best
            total+=1
    print(total,'exact budgeted schedules matched exhaustive selection')

if __name__=='__main__':check()
