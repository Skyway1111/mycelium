"""Bound transfers of frozen prices under arbitrary permutations of both endpoint alphabets."""
import argparse
import csv
from collections import defaultdict
import numpy as np
from bulk_price import HERE
from graph import canonical, relation
from structural import edgecount, site


def transfers():
    a=np.zeros((4,2,16,16),dtype=np.int32)
    for digit in range(4):
        for v in range(2):
            for source in range(1,16):
                for w in range(2):
                    end=site(digit&1,digit>>1,source,v,w)
                    if end:a[digit,v,source,end]+=1
    return a


def areas(L,keys,step):
    # All entries and all nonnegative partial sums fit below 4^L.
    assert 2*L<31
    x,y=np.array(keys,dtype=np.int32).T
    counts=np.zeros((len(keys),16),dtype=np.int32);counts[:,15]=1
    all_symbols=step.sum(axis=1,dtype=np.int32)
    for h in range(L):
        digits=((x>>h)&1)+2*((y>>h)&1)
        new=np.empty_like(counts)
        for d in range(4):
            which=digits==d
            new[which]=counts[which]@all_symbols[d]
        counts=new
    return counts.sum(axis=1)


def degrees(L,s,t,step):
    labels=np.arange(1<<L)
    counts=np.zeros((len(labels),16),dtype=np.int32);counts[:,15]=1
    for h in range(L):
        d=(s>>h&1)+2*(t>>h&1)
        new=np.empty_like(counts)
        for x in (0,1):
            which=((labels>>h)&1)==x
            new[which]=counts[which]@step[d,x]
        counts=new
    return counts.sum(axis=1)


def keys_for(L):
    half=1<<(L-1)
    return [(s,t) for s in range(0,half,2) for t in range(s,half,2)
            if (s,t)==canonical(L,s,t)[:2]]

def matching_areas(L,prices,step):
    # Even digits with a zero top bit contain a representative of every affine class.
    split=L//2
    def half(width,prefix):
        digits=np.arange(0,1<<width,2,dtype=np.int32) if prefix else np.arange(1<<(width-1),dtype=np.int32)
        x=np.repeat(digits,len(digits));y=np.tile(digits,len(digits))
        mass=np.zeros((len(x),16),dtype=np.int32)
        if prefix:mass[:,15]=1
        else:mass[:,1:]=1
        trans=step.sum(axis=1,dtype=np.int32)
        for h in (range(width) if prefix else reversed(range(width))):
            code=((x>>h)&1)+2*((y>>h)&1)
            new=np.empty_like(mass)
            for d in range(4):
                sel=code==d
                new[sel]=mass[sel]@(trans[d] if prefix else trans[d].T)
            mass=new
        unique,inv=np.unique(mass,axis=0,return_inverse=True)
        groups=[[] for _ in unique]
        for i,j in enumerate(inv):groups[j].append((int(x[i]),int(y[i])))
        return unique.astype(np.float64),groups
    left,ls=half(split,True);right,rs=half(L-split,False)
    wanted=np.array(sorted({edgecount(L,*key,15) for key in prices}),dtype=np.int64)
    found=defaultdict(set)
    # The dot has nonnegative integer terms and counts at most 4^L pairs.
    assert 2*L<53
    for first in range(0,len(left),128):
        sums=(left[first:first+128]@right.T).astype(np.int64)
        idx=np.minimum(np.searchsorted(wanted,sums),len(wanted)-1)
        for i,j in zip(*np.where(wanted[idx]==sums)):
            group=found[int(sums[i,j])]
            for a,b in ls[first+i]:
                for u,v in rs[j]:
                    group.add(canonical(L,a+(u<<split),b+(v<<split))[:2])
    return found


def interesting(groups,prices):
    return [group for group in groups if len({prices.get(key,0) for key in group})>1]


def main(smoke):
    step=transfers()
    if smoke:
        checks=0
        for L in range(3,8):
            keys=keys_for(L)
            expected=defaultdict(set)
            for key,number in zip(keys,areas(L,keys,step),strict=True):
                direct=relation(L,*key);counts=degrees(L,*key,step)
                assert np.array_equal(direct,direct.T)
                assert number==direct.sum() and np.array_equal(counts,direct.sum(axis=1))
                expected[int(number)].add(key)
                checks+=1
            assert expected==matching_areas(L,keys,step)
        print(checks,'complete graphs matched independent raw enumeration')
        return
    groups=defaultdict(dict)
    for line in (HERE/'tmp'/'bulk-patterns.txt').read_text().splitlines():
        L,s,t,g,c=map(int,line.split());key=canonical(L,s,t)[:2]
        assert groups[L].get(key,g)==g
        groups[L][key]=g
    with (HERE/'catalogue-isomorphisms.csv').open('w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('width classes priced area_candidates degree_candidates'.split())
        for L in sorted(groups):
            prices=groups[L]
            by=matching_areas(L,prices,step)
            assert set(prices)<=set().union(*by.values())
            possible=interesting(by.values(),prices);stage1=sum(map(len,possible))
            by_degree=[]
            for group in possible:
                by=defaultdict(list)
                for key in group:by[np.sort(degrees(L,*key,step)).tobytes()].append(key)
                by_degree.extend(interesting(by.values(),prices))
            m=1<<(L-3)
            row=(L,m*(m+1),len(prices),stage1,sum(map(len,by_degree)))
            out.writerow(row);f.flush();print(*row,flush=True)
            assert not by_degree, f'price transfers still possible at width {L}: {by_degree}'


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true')
    main(parser.parse_args().smoke)
