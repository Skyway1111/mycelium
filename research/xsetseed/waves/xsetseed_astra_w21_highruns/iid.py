"""Disjoint-window selection and complete product-score reporting."""
from collections import defaultdict
from functools import cache
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import argparse
import json

import numpy as np

from geometry import HERE, grid, shifts, w19
from reporter import native
from soft import library, PROB, SCORE_LOW, SCORE_HIGH, SCORE_TICK
from midpoint import normalization, shear, cap_factor
from cap_rates import certified, PARAMS
import catalogue

STEP=4096
GRAY_WIDTHS=(10,11,12)


@cache
def reference(L):
    return library(L)


@cache
def templates():
    return tuple(L for L in (7,8,9) if (HERE/f'scores-{L}-0-0.npz').exists())


def normalized(G,a,h,L):
    mask=(1<<L)-1
    return normalization((G>>h)&mask,(G>>(a+h))&mask,L)


@cache
def score_cut(L):
    return Q(2,5)*int(reference(L)[2].max())*SCORE_HIGH/PROB


@cache
def gray_cost(L):
    _,side,area=certified(L)
    denom=1<<30
    side=max(Q(0),Q((side*denom).__ceil__(),denom))
    area=Q((area*denom).__ceil__(),denom)
    return -(3*side+area)/4,(side-area)/4


def block_cost(item):
    _,L,*spec=item
    if not spec:return reference(L)[3],score_cut(L)
    if spec==['gray']:return gray_cost(L)
    kind,k,_,E=spec
    gain,side,area,_=catalogue.costs(kind,L,k,E)
    return gain,(side-area)/4


def choose(n,G):
    a,b=shifts(n)
    end=62*n//1600
    if end<7:return []
    mask=(1<<end)-1
    lanes=[((G>>offset)&mask).to_bytes((end+7)//8,'little') for offset in (0,a)]
    left=right=0
    best=[Q(0)]*(end+1)
    last=[None]*(end+1)
    catalog=catalogue.patterns() if end>=10 else {}
    for j in range(1,end+1):
        byte,bit=divmod(j-1,8)
        # The newest site occupies bit 15 of each rolling window.
        left=(left>>1)|(((lanes[0][byte]>>bit)&1)<<15)
        right=(right>>1)|(((lanes[1][byte]>>bit)&1)<<15)
        best[j]=best[j-1]
        for L in range(7,min(16,j)+1):
            h=j-L
            key=(L,left>>(16-L),right>>(16-L))
            options=[]
            if key in catalog:
                val,spec=catalog[key]
                options.append((val,(h,L,*spec)))
            if L in templates() or L in GRAY_WIDTHS:
                try:normalization(key[1],key[2],L)
                except ValueError:pass
                else:
                    window=(h,L) if L in templates() else (h,L,'gray')
                    options.append((block_cost(window)[0],window))
            for val,item in options:
                if best[h]+val>best[j]:best[j],last[j]=best[h]+val,item
    hits=[]
    while end:
        item=last[end]
        if item:hits.append(item);end=item[0]
        else:end-=1
    hits.reverse()
    budget=n-2*b-62*n//1600
    total=sum(block_cost(item)[1] for item in hits)
    if Q(a,4)+total>budget:
        dropped=set()
        for item in sorted(hits,key=lambda item:block_cost(item)[0]/block_cost(item)[1]):
            dropped.add(item);total-=block_cost(item)[1]
            if Q(a,4)+total<=budget:break
        hits=[item for item in hits if item not in dropped]
    return hits


def translations(G,a,spans):
    return [normalized(G,a,h,L) for h,L in spans]


def word_digits(code,widths):
    out=[]
    for L in widths:
        out.append(code% (1<<L));code>>=L
    return out


def canonical_keys(base,widths,norms,side):
    size=1<<sum(widths)
    result=[]
    for code in range(size):
        out=shift=0
        for v,L,(mx,my,active) in zip(word_digits(code,widths),widths,norms):
            out|=(v^mx if side==0 else shear(v^my,L,active))<<shift
            shift+=L
        result.append(base[out])
    return result


def iset(ids):
    return sum(1<<int(i) for i in ids)


@cache
def dictionaries(widths):
    items=[reference(L) for L in widths]
    size=1<<sum(widths)
    digits=np.array([word_digits(j,widths) for j in range(size)])
    buckets=defaultdict(lambda:defaultdict(int))
    local_edges=[list(zip(*np.where(tau>=0))) for _,_,tau,_,_ in items]
    for choices in product(*local_edges):
        x=y=off=score=0
        for L,(v,w),(_,_,tau,_,_) in zip(widths,choices,items):
            x|=int(v)<<off;y|=int(w)<<off;off+=L
            score+=int(tau[v,w])
        buckets[score//(PROB*STEP)][x]|=1<<y
    alphabets=[range(U.shape[1]) for U,V,tau,gain,E in items]
    centers=list(product(*alphabets))
    def scores(center,side):
        return sum(items[i][side][digits[:,i],z] for i,z in enumerate(center))
    vectors=[(scores(center,0),scores(center,1)) for center in centers]
    result=[]
    d=len(widths)
    # An integer upper bound for d^(2/3), then convert bits to score units.
    root=0
    while root**3<d*d:root+=1
    slack=1+int(root/SCORE_LOW)
    for k,masks in sorted(buckets.items()):
        threshold=k*STEP-slack
        if d==1:
            # This finite sharpening never changes the growing product bounds.
            U,V=items[0][:2]
            feasible=min(int(np.minimum(U[x],V[y]).max())
                         for x,mask in masks.items() for y in range(size) if (mask>>y)&1)
            threshold=max(threshold,feasible)
        remaining=sum(mask<<(size*x) for x,mask in masks.items())
        candidates=[]
        for A,B in vectors:
            left=np.flatnonzero(A>=threshold);right=np.flatnonzero(B>=threshold)
            side=iset(right)
            area=sum((side&masks[int(x)])<<(int(x)*size) for x in left if int(x) in masks)
            if area:candidates.append((left,right,area))
        available=0
        for _,_,area in candidates:available|=area
        if remaining & ~available:
            # A short batch can precede the asymptotic concentration regime.
            result.append((k,[[[0] for _ in range(size)] for _ in range(2)]))
            continue
        chosen=[]
        while remaining:
            idx=max(range(len(candidates)),key=lambda i:(remaining&candidates[i][2]).bit_count())
            left,right,area=candidates[idx]
            assert area&remaining
            chosen.append((left,right));remaining&=~area
        tables=[[[] for _ in range(size)] for _ in (0,1)]
        for idx,(left,right) in enumerate(chosen):
            for z in left:tables[0][z].append(idx)
            for z in right:tables[1][z].append(idx)
        result.append((k,tables))
    return result


def prepare(n,G,k1,spans,forced_cut=None):
    a,b=shifts(n);seenbits=0
    if forced_cut is not None and not 0<=forced_cut<n:raise ValueError('cut must lie in [0,n)')
    for h,L,*_ in spans:
        if h<0 or h+L>n-a or (seenbits & (((1<<L)-1)<<h)):raise ValueError('invalid score window')
        seenbits|=((1<<L)-1)<<h
    if not spans:
        g=a//4 if forced_cut is None else forced_cut
        seen,axes=grid(n,g,k1)
        return [(g,(seen,axes,[]))]
    batch=max(1,(n.bit_length()-1)//8)
    choices=[]
    soft_spans=[item for item in spans if len(item)==2]
    literal=[];shift=balance=Q(0)
    for L in GRAY_WIDTHS:
        inherited=[(h,L) for h,width,*spec in spans if width==L and spec==['gray']]
        if inherited:shift+=len(inherited)*gray_cost(L)[1]
        for start in range(0,len(inherited),batch):
            group=inherited[start:start+batch]
            count=len(group);slack=1
            while slack**3<count**2:slack+=1
            params=[(L,(G>>h)% (1<<L),(G>>(a+h))% (1<<L)) for h,_ in group]
            threshold=int(Q(PARAMS[L][0],20)*count-5*slack)
            literal.append((group,cap_factor(params,threshold)))
    for item in (item for item in spans if len(item)>2 and item[2]!='gray'):
        h,L,kind,k,good,E=item
        key=(L,(G>>h)% (1<<L),(G>>(a+h))% (1<<L))
        if catalogue.patterns().get(key,(None,None))[1]!=(kind,k,good,E):
            raise ValueError('uncertified literal factor')
        _,side,area,diff=catalogue.costs(kind,L,k,E)
        reverse=balance*diff>0
        literal.append(catalogue.factor(G,a,item,reverse))
        balance+=-diff if reverse else diff
        shift+=(side-area)/4
    if any(len(item)>2 and item[2]=='gray' and (len(item)!=3 or item[1] not in GRAY_WIDTHS) for item in spans):
        raise ValueError('unsupported midpoint window')
    for start in range(0,len(soft_spans),batch):
        group=tuple(soft_spans[start:start+batch])
        widths=tuple(L for _,L in group)
        norms=translations(G,a,group)
        options=[]
        for k,tables in dictionaries(widths):
            keys=[canonical_keys(table,widths,norms,side) for side,table in enumerate(tables)]
            options.append((k,(group,keys)))
        choices.append(options)
    plans=[]
    grids={}
    for selected in product(*choices):
        k=sum(opt[0] for opt in selected)
        g=int(Q(a,4)+shift+Q(2,5)*k*STEP*SCORE_TICK) if forced_cut is None else forced_cut
        if g not in grids:grids[g]=grid(n,g,k1)
        seen,axes=grids[g]
        if any((seen&((1<<(h+L))-1))!=(1<<(h+L))-1 for h,L,*_ in spans):
            raise ValueError('the cut hides part of a selected score window')
        plans.append((g,(seen,axes,literal+[opt[1] for opt in selected])))
    return plans


def solve(instance,python=False):
    n=instance['n'];N=1<<n
    k1,k2,G=(instance[k]%N for k in ('K1','K2','G'));rows=instance['rows']
    if n<8 or not(k1&k2&1) or len(rows)!=n or any(not(0<=l<N and 0<=r<N and t in (0,1)) for l,r,t in rows):
        raise ValueError('invalid instance')
    if len(w19.Elim([l|(r<<n) for l,r,_ in rows]).pivots)!=n:raise ValueError('matrix lacks full rank')
    spans=instance['blocks'] if 'blocks' in instance else choose(n,G)
    plans=prepare(n,G,k1,spans,instance.get('cut'))
    by_cut=defaultdict(list)
    for g,part in plans:by_cut[g].append(part)
    found=set()
    for g,parts in by_cut.items():
        if not python and n<=64 and g<=20 and all(sum(L for h,L in locations)<=25 for _,_,factors in parts for locations,_ in factors) and (HERE/'native').is_file():
            found.update(native(n,g,n,0,'file',G,k1,k2,parts,rows))
        else:
            for part in parts:found.update(w19.prefix(n,k1,k2,G,rows,g,part))
    return sorted(found)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('instance',type=Path)
    p.add_argument('--python',action='store_true')
    args=p.parse_args()
    print(json.dumps(solve(json.loads(args.instance.read_text()),args.python)))
